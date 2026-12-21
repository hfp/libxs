/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/

/* Bins along an axis for the split of libxs_kdtree_bvh. */
#define INTERNAL_LIBXS_KDTREE_BINS 16

/* Context of the split of libxs_kdtree_bvh: the boxes. */
LIBXS_EXTERN_C typedef struct internal_libxs_kdtree_bvh_t {
  const float* box;
} internal_libxs_kdtree_bvh_t;

LIBXS_EXTERN_C typedef struct internal_libxs_kdtree2d_ctx_t {
  const double* pts;
  const int* idx;
  const unsigned char* used;
  double qx, qy;
} internal_libxs_kdtree2d_ctx_t;

LIBXS_EXTERN_C typedef struct internal_libxs_kdtree_ctx_t {
  const double* pts;
  const int* idx;
  const unsigned char* used;
  const double* query;
  int ndims, stride;
} internal_libxs_kdtree_ctx_t;

LIBXS_EXTERN_C typedef struct internal_libxs_kdtree_knn_ctx_t {
  const double* pts;
  const int* idx;
  const unsigned char* used;
  const double* query;
  int* out_idx;
  double* out_dist2;
  double max_dist2;
  int ndims, stride, k, count;
} internal_libxs_kdtree_knn_ctx_t;

/* A subtree waiting in best-bin-first order: range and depth, and a lower bound of its squared distance. */
LIBXS_EXTERN_C typedef struct internal_libxs_kdtree_bbf_t {
  double bound;
  int lo, hi, depth;
} internal_libxs_kdtree_bbf_t;

/* The state of libxs_kdtree_visit: the bound is the visitor's latest answer. */
LIBXS_EXTERN_C typedef struct internal_libxs_kdtree_walk_t {
  const double* pts;
  const int* idx;
  const double* query;
  libxs_kdtree_visit_t visit;
  void* data;
  double bound;
  int ndims, stride, count;
} internal_libxs_kdtree_walk_t;


LIBXS_API_INLINE void internal_libxs_kdtree2d_build(
  const double* pts, int* idx, int lo, int hi, int depth)
{
  if (hi - lo > 1) {
    const int mid = lo + (hi - lo) / 2;
    const int k = depth & 1;
    int l = lo, r = hi - 1;
    while (l < r) {
      const double pivot = pts[2 * idx[mid] + k];
      int ll = l, rr = r;
      while (ll <= rr) {
        while (pts[2 * idx[ll] + k] < pivot) ++ll;
        while (pts[2 * idx[rr] + k] > pivot) --rr;
        if (ll <= rr) {
          { const int t = idx[ll]; idx[ll] = idx[rr]; idx[rr] = t; }
          ++ll; --rr;
        }
      }
      if (mid <= rr) r = rr;
      else if (mid >= ll) l = ll;
      else break;
    }
    internal_libxs_kdtree2d_build(pts, idx, lo, mid, depth + 1);
    internal_libxs_kdtree2d_build(pts, idx, mid + 1, hi, depth + 1);
  }
}


LIBXS_API_INTERN void internal_libxs_kdtree2d_build_entry(const double* pts, int* idx, int n);
LIBXS_API_INTERN void internal_libxs_kdtree2d_build_entry(const double* pts, int* idx, int n)
{
  if (NULL != pts && NULL != idx && n > 1) {
    internal_libxs_kdtree2d_build(pts, idx, 0, n, 0);
  }
}


LIBXS_API_INLINE int internal_libxs_kdtree2d_find(
  const internal_libxs_kdtree2d_ctx_t* ctx,
  int lo, int hi, int depth, double best_d2, int best_idx)
{
  if (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    const int k = depth & 1;
    const int pi = ctx->idx[mid];
    double split, dist;
    int near_lo, near_hi, far_lo, far_hi;
    if (NULL == ctx->used || 0 == ctx->used[pi]) {
      const double dx = ctx->pts[2*pi] - ctx->qx;
      const double dy = ctx->pts[2*pi+1] - ctx->qy;
      const double d2 = dx * dx + dy * dy;
      if (d2 <= best_d2) { best_d2 = d2; best_idx = pi; }
    }
    split = (0 == k) ? ctx->pts[2*pi] : ctx->pts[2*pi+1];
    dist = (0 == k) ? (ctx->qx - split) : (ctx->qy - split);
    if (dist <= 0) {
      near_lo = lo; near_hi = mid; far_lo = mid + 1; far_hi = hi;
    }
    else {
      near_lo = mid + 1; near_hi = hi; far_lo = lo; far_hi = mid;
    }
    best_idx = internal_libxs_kdtree2d_find(
      ctx, near_lo, near_hi, depth + 1, best_d2, best_idx);
    if (best_idx >= 0) {
      const double dx = ctx->pts[2*best_idx] - ctx->qx;
      const double dy = ctx->pts[2*best_idx+1] - ctx->qy;
      best_d2 = dx * dx + dy * dy;
    }
    if (dist * dist < best_d2) {
      best_idx = internal_libxs_kdtree2d_find(
        ctx, far_lo, far_hi, depth + 1, best_d2, best_idx);
    }
  }
  return best_idx;
}


LIBXS_API_INTERN int internal_libxs_kdtree2d_nearest_entry(
  const double* pts, const int* idx, const unsigned char* used,
  int n, double x, double y, double max_dist2);
LIBXS_API_INTERN int internal_libxs_kdtree2d_nearest_entry(
  const double* pts, const int* idx, const unsigned char* used,
  int n, double x, double y, double max_dist2)
{
  int result = -1;
  if (NULL != pts && NULL != idx && 0 < n) {
    internal_libxs_kdtree2d_ctx_t ctx;
    ctx.pts = pts; ctx.idx = idx; ctx.used = used;
    ctx.qx = x; ctx.qy = y;
    result = internal_libxs_kdtree2d_find(&ctx, 0, n, 0, max_dist2, -1);
  }
  return result;
}


/**
 * libxs_kdtree_split_middle: the axis of largest extent at the middle of its range (threshold), the
 * points below first (idx reordered); returns zero for a split, nonzero for a leaf (no extent).
 */
LIBXS_API_INLINE int internal_libxs_kdtree_middle(int* dim, int* pos, double* threshold,
  const double* pts, int* idx, int count, int ndims, int stride)
{
  double ext = 0, lo = 0, hi = 0;
  int result = 1, best = -1, d, i;
  for (d = 0; d < ndims; ++d) {
    double a = pts[(size_t)idx[0] * stride + d], b = a;
    for (i = 1; i < count; ++i) {
      const double x = pts[(size_t)idx[i] * stride + d];
      if (x < a) a = x;
      else if (b < x) b = x;
    }
    if (ext < b - a) {
      ext = b - a;
      lo = a;
      hi = b;
      best = d;
    }
  }
  if (0 <= best) {
    const double mid = lo + 0.5 * (hi - lo);
    int l = 0;
    for (i = 0; i < count; ++i) {
      if (pts[(size_t)idx[i] * stride + best] < mid) {
        const int t = idx[l];
        idx[l] = idx[i];
        idx[i] = t;
        ++l;
      }
    }
    *dim = best;
    *pos = l;
    *threshold = mid;
    result = ((0 < l && l < count) ? 0 : 1);
  }
  return result;
}


/* Midway between the largest coordinate along dim of the left entries (pos) and the smallest of the right. */
LIBXS_API_INLINE double internal_libxs_kdtree_midway(const double* pts, const int* idx,
  int pos, int count, int dim, int stride)
{
  double a = pts[(size_t)idx[0] * stride + dim], b = pts[(size_t)idx[pos] * stride + dim];
  int i;
  for (i = 1; i < pos; ++i) a = LIBXS_MAX(a, pts[(size_t)idx[i] * stride + dim]);
  for (i = pos + 1; i < count; ++i) b = LIBXS_MIN(b, pts[(size_t)idx[i] * stride + dim]);
  return a + 0.5 * (b - a);
}


/* nleaves: the leaves (nonempty nodes without children) so far, in preorder as partition counts */
LIBXS_API_INLINE void internal_libxs_kdtree_build(
  const double* pts, int* idx, int lo, int hi,
  int ndims, int stride, int min_leaf,
  libxs_kdtree_split_t split_fn, void* split_ctx, int depth, int* nleaves)
{
  const int count = hi - lo;
  if (count > 1 && count > min_leaf) {
    double threshold = HUGE_VAL; /* not kept: the tree is implicit in idx */
    int k = 0, pos = 0, do_split = 1;
    if (libxs_kdtree_split_middle == split_fn) {
      do_split = (0 == internal_libxs_kdtree_middle(&k, &pos, &threshold, pts, idx + lo, count, ndims, stride));
    }
    else if (NULL != split_fn) {
      do_split = (0 == split_fn(
        &k, &pos, &threshold, pts, idx + lo, count, depth, *nleaves, split_ctx));
    }
    else {
      k = depth % ndims;
      pos = count / 2;
    }
    if (0 != do_split && pos > 0 && pos < count) {
      const int mid = lo + pos;
      if (NULL == split_fn) {
        int l = lo, r = hi - 1;
        while (l < r) {
          const double pivot = pts[(size_t)idx[mid] * stride + k];
          int ll = l, rr = r;
          while (ll <= rr) {
            while (pts[(size_t)idx[ll] * stride + k] < pivot) ++ll;
            while (pts[(size_t)idx[rr] * stride + k] > pivot) --rr;
            if (ll <= rr) {
              { const int t = idx[ll]; idx[ll] = idx[rr]; idx[rr] = t; }
              ++ll; --rr;
            }
          }
          if (mid <= rr) r = rr;
          else if (mid >= ll) l = ll;
          else break;
        }
      }
      /**
       * idx[mid] is the PIVOT and belongs to neither subtree, exactly as the
       * two-dimensional specialization above splits and as the query traversals
       * assume when they read the split value from idx[mid] and descend
       * [lo,mid) and [mid+1,hi).
       *
       * Recursing into [mid,hi) instead put the pivot in the right subtree, so
       * every deeper node of that subtree sat at a different position than a
       * query computes for [mid+1,hi). The searches then pruned against split
       * values belonging to other nodes and discarded regions that held closer
       * points: libxs_kdtree_nearest returned a non-nearest point on 6 of 20
       * random three-dimensional queries. The 2-D path was unaffected, which is
       * why the callers in libxs_math (all two-dimensional) never saw it.
       */
      internal_libxs_kdtree_build(pts, idx, lo, mid,
        ndims, stride, min_leaf, split_fn, split_ctx, depth + 1, nleaves);
      internal_libxs_kdtree_build(pts, idx, mid + 1, hi,
        ndims, stride, min_leaf, split_fn, split_ctx, depth + 1, nleaves);
    }
    else ++*nleaves;
  }
  else if (0 < count) ++*nleaves;
}


LIBXS_API int libxs_kdtree_split_median(int* dim, int* pos, double* threshold,
  const double* pts, int* idx, int count, int depth, int nleaves, void* ctx)
{
  LIBXS_UNUSED(dim);
  LIBXS_UNUSED(pos);
  LIBXS_UNUSED(threshold);
  LIBXS_UNUSED(pts);
  LIBXS_UNUSED(idx);
  LIBXS_UNUSED(count);
  LIBXS_UNUSED(depth);
  LIBXS_UNUSED(nleaves);
  LIBXS_UNUSED(ctx);
  return 1; /* a marker: the tree splits itself */
}


LIBXS_API int libxs_kdtree_split_middle(int* dim, int* pos, double* threshold,
  const double* pts, int* idx, int count, int depth, int nleaves, void* ctx)
{
  LIBXS_UNUSED(dim);
  LIBXS_UNUSED(pos);
  LIBXS_UNUSED(threshold);
  LIBXS_UNUSED(pts);
  LIBXS_UNUSED(idx);
  LIBXS_UNUSED(count);
  LIBXS_UNUSED(depth);
  LIBXS_UNUSED(nleaves);
  LIBXS_UNUSED(ctx);
  return 1; /* a marker: the tree splits itself */
}


LIBXS_API void libxs_kdtree_build(
  const double* pts, int* idx, int n, int ndims, int stride,
  const libxs_kdtree_config_t* config)
{
  if (NULL != pts && NULL != idx && n > 1 && ndims > 0) {
    const int min_leaf = (NULL != config) ? config->min_leaf : 0;
    /* libxs_kdtree_split_median is the default (NULL) */
    libxs_kdtree_split_t split_fn = (NULL != config && libxs_kdtree_split_median != config->split)
      ? config->split : NULL;
    void* split_ctx = (NULL != config) ? config->ctx : NULL;
    if (2 == ndims && 2 == stride && NULL == split_fn && 0 >= min_leaf) {
      internal_libxs_kdtree2d_build_entry(pts, idx, n);
    }
    else {
      int nleaves = 0;
      internal_libxs_kdtree_build(pts, idx, 0, n, ndims, stride,
        min_leaf, split_fn, split_ctx, 0, &nleaves);
    }
  }
}


LIBXS_API int libxs_kdtree_partition(
  const double* pts, int* idx, int n, int ndims, int stride,
  int* assignments, const libxs_kdtree_config_t* config)
{
  int result = 0;
  if (NULL != pts && NULL != idx && n > 0 && ndims > 0
    && NULL != assignments)
  {
    const int min_leaf = (NULL != config) ? config->min_leaf : 0;
    /* libxs_kdtree_split_median is the default (NULL) */
    libxs_kdtree_split_t split_fn = (NULL != config && libxs_kdtree_split_median != config->split)
      ? config->split : NULL;
    void* split_ctx = (NULL != config) ? config->ctx : NULL;
    /**
     * Pending nodes, at most one per leaf still to come. A fixed depth dropped
     * the children of an unbalanced split chain silently, leaving their points
     * in leaf zero: a split that peels min_leaf points at a time is n/min_leaf
     * deep.
     */
    libxs_kdtree_node_t *const nodes = (NULL != config) ? config->nodes : NULL;
    int stack_pool = 0, sp = 0, nnodes = 0;
    int* const stack_lo = (int*)internal_libxs_scratch_malloc(
      (size_t)4 * (n + 1) * sizeof(int), &stack_pool);
    int* const stack_hi = (NULL != stack_lo) ? (stack_lo + n + 1) : NULL;
    int* const stack_depth = (NULL != stack_lo) ? (stack_hi + n + 1) : NULL;
    int* const stack_parent = (NULL != stack_lo) ? (stack_depth + n + 1) : NULL; /* next to patch */
    if (NULL != stack_lo) {
      stack_lo[0] = 0; stack_hi[0] = n; stack_depth[0] = 0; stack_parent[0] = -1; sp = 1;
    }
    while (sp > 0) { /* preorder: a node, then its left part, then its right part */
      const int lo = stack_lo[--sp];
      const int hi = stack_hi[sp];
      const int depth = stack_depth[sp];
      const int parent = stack_parent[sp];
      const int count = hi - lo, node = nnodes;
      double threshold = HUGE_VAL;
      int k = 0, pos = 0, is_leaf = 0;
      if (NULL != nodes) {
        if (0 <= parent) nodes[parent].next = node;
        ++nnodes;
      }
      if (count <= 1 || count <= min_leaf) {
        is_leaf = 1;
      }
      else if (libxs_kdtree_split_middle == split_fn) {
        is_leaf = internal_libxs_kdtree_middle(&k, &pos, &threshold, pts, idx + lo, count, ndims, stride);
      }
      else if (NULL != split_fn) {
        is_leaf = (0 != split_fn(&k, &pos, &threshold, pts, idx + lo,
          count, depth, result, split_ctx));
      }
      else {
        k = depth % ndims;
        pos = count / 2;
      }
      if (0 != is_leaf || pos < 1 || pos >= count) {
        int i;
        for (i = lo; i < hi; ++i) assignments[idx[i]] = result;
        if (NULL != nodes) {
          nodes[node].threshold = 0;
          nodes[node].dim = -1;
          nodes[node].next = result;
        }
        ++result;
      }
      else {
        const int mid = lo + pos;
        if (NULL == split_fn) {
          int l = lo, r = hi - 1;
          while (l < r) {
            const double pivot = pts[(size_t)idx[mid] * stride + k];
            int ll = l, rr = r;
            while (ll <= rr) {
              while (pts[(size_t)idx[ll] * stride + k] < pivot) ++ll;
              while (pts[(size_t)idx[rr] * stride + k] > pivot) --rr;
              if (ll <= rr) {
                { const int t = idx[ll]; idx[ll] = idx[rr]; idx[rr] = t; }
                ++ll; --rr;
              }
            }
            if (mid <= rr) r = rr;
            else if (mid >= ll) l = ll;
            else break;
          }
        }
        if (NULL != nodes) {
          if (HUGE_VAL == threshold) {
            threshold = internal_libxs_kdtree_midway(pts, idx + lo, pos, count, k, stride);
          }
          nodes[node].threshold = threshold;
          nodes[node].dim = k;
          nodes[node].next = -1; /* the right part's node, once it is taken */
        }
        stack_lo[sp] = mid; stack_hi[sp] = hi;
        stack_depth[sp] = depth + 1; stack_parent[sp] = node; ++sp;
        stack_lo[sp] = lo; stack_hi[sp] = mid;
        stack_depth[sp] = depth + 1; stack_parent[sp] = -1; ++sp;
      }
    }
    internal_libxs_scratch_free(stack_lo, stack_pool);
  }
  return result;
}


LIBXS_API int libxs_kdtree_descend(const libxs_kdtree_node_t nodes[], const double point[])
{
  int result = -1;
  if (NULL != nodes && NULL != point) {
    int i = 0;
    while (0 <= i && 0 <= nodes[i].dim) { /* preorder: every step leads forward */
      const int j = (point[nodes[i].dim] < nodes[i].threshold ? (i + 1) : nodes[i].next);
      i = (i < j ? j : -1);
    }
    if (0 <= i) result = nodes[i].next;
  }
  return result;
}


/**
 * Split of libxs_kdtree_bvh (libxs_kdtree_split_t, ctx: internal_libxs_kdtree_bvh_t): the centers (pts, 3 per box) are binned along
 * each axis, and the plane between two bins whose sides have the least sum of surface area times count (SAH) wins;
 * the boxes of the bins below it go first (idx reordered). Returns zero for a split, nonzero for a leaf (no extent).
 */
LIBXS_API_INLINE int internal_libxs_kdtree_sah(int* dim, int* pos, double* threshold,
  const double* pts, int* idx, int count, int depth, int nleaves, void* ctx)
{
  const float* const box = ((const internal_libxs_kdtree_bvh_t*)ctx)->box;
  double lo[3], hi[3], best = HUGE_VAL;
  int result = 1, bdim = -1, bsplit = -1, i, j, k, m;
  LIBXS_UNUSED(threshold);
  LIBXS_UNUSED(depth);
  LIBXS_UNUSED(nleaves);
  for (k = 0; k < 3; ++k) lo[k] = hi[k] = pts[3 * (size_t)idx[0] + k];
  for (i = 1; i < count; ++i) {
    for (k = 0; k < 3; ++k) {
      const double c = pts[3 * (size_t)idx[i] + k];
      lo[k] = LIBXS_MIN(lo[k], c);
      hi[k] = LIBXS_MAX(hi[k], c);
    }
  }
  for (k = 0; k < 3; ++k) {
    const double ext = hi[k] - lo[k];
    double blo[INTERNAL_LIBXS_KDTREE_BINS][3], bhi[INTERNAL_LIBXS_KDTREE_BINS][3], area[INTERNAL_LIBXS_KDTREE_BINS];
    double a[3], b[3];
    int nbin[INTERNAL_LIBXS_KDTREE_BINS], below[INTERNAL_LIBXS_KDTREE_BINS], n;
    if (0 < ext) {
      for (j = 0; j < INTERNAL_LIBXS_KDTREE_BINS; ++j) {
        nbin[j] = 0;
        for (m = 0; m < 3; ++m) {
          blo[j][m] = HUGE_VAL;
          bhi[j][m] = -HUGE_VAL;
        }
      }
      for (i = 0; i < count; ++i) { /* boxes binned by their centers */
        const float* const x = box + 6 * (size_t)idx[i];
        const int q = (int)(INTERNAL_LIBXS_KDTREE_BINS * (pts[3 * (size_t)idx[i] + k] - lo[k]) / ext);
        const int bin = LIBXS_CLMP(q, 0, INTERNAL_LIBXS_KDTREE_BINS - 1);
        ++nbin[bin];
        for (m = 0; m < 3; ++m) {
          blo[bin][m] = LIBXS_MIN(blo[bin][m], x[m]);
          bhi[bin][m] = LIBXS_MAX(bhi[bin][m], x[3 + m]);
        }
      }
      for (m = 0; m < 3; ++m) {
        a[m] = HUGE_VAL;
        b[m] = -HUGE_VAL;
      }
      for (j = 0, n = 0; j < INTERNAL_LIBXS_KDTREE_BINS; ++j) { /* bins up to j: count and area */
        n += nbin[j];
        for (m = 0; m < 3; ++m) {
          a[m] = LIBXS_MIN(a[m], blo[j][m]);
          b[m] = LIBXS_MAX(b[m], bhi[j][m]);
        }
        below[j] = n;
        area[j] = (0 < n ? ((b[0] - a[0]) * (b[1] - a[1]) + (b[1] - a[1]) * (b[2] - a[2]) + (b[2] - a[2]) * (b[0] - a[0])) : 0);
      }
      for (m = 0; m < 3; ++m) {
        a[m] = HUGE_VAL;
        b[m] = -HUGE_VAL;
      }
      for (j = INTERNAL_LIBXS_KDTREE_BINS - 1, n = 0; 0 < j; --j) { /* bins from j on against those below */
        n += nbin[j];
        for (m = 0; m < 3; ++m) {
          a[m] = LIBXS_MIN(a[m], blo[j][m]);
          b[m] = LIBXS_MAX(b[m], bhi[j][m]);
        }
        if (0 < n && 0 < below[j - 1]) {
          const double cost = area[j - 1] * below[j - 1]
                            + ((b[0] - a[0]) * (b[1] - a[1]) + (b[1] - a[1]) * (b[2] - a[2]) + (b[2] - a[2]) * (b[0] - a[0])) * n;
          if (cost < best) {
            best = cost;
            bdim = k;
            bsplit = j;
          }
        }
      }
    }
  }
  if (0 <= bdim) { /* the bins below bsplit first */
    const double ext = hi[bdim] - lo[bdim];
    int l = 0;
    for (i = 0; i < count; ++i) {
      const int q = (int)(INTERNAL_LIBXS_KDTREE_BINS * (pts[3 * (size_t)idx[i] + bdim] - lo[bdim]) / ext);
      if (LIBXS_CLMP(q, 0, INTERNAL_LIBXS_KDTREE_BINS - 1) < bsplit) {
        const int t = idx[l];
        idx[l] = idx[i];
        idx[i] = t;
        ++l;
      }
    }
    *dim = bdim;
    *pos = l;
    result = ((0 < l && l < count) ? 0 : 1);
  }
  return result;
}


LIBXS_API int libxs_kdtree_bvh(int node[], float nodebox[], int items[], int* nnodes,
  const float box[], int n, int leaf)
{
  int result = ((NULL != nnodes && 0 <= n && (0 == n || (NULL != node && NULL != nodebox && NULL != items
    && NULL != box))) ? EXIT_SUCCESS : EXIT_FAILURE);
  int pool_pts = 0, pool_work = 0, pool_tree = 0, nn = 0, i, j;
  double* const pts = ((EXIT_SUCCESS == result && 0 < n)
    ? (double*)internal_libxs_scratch_malloc(sizeof(double) * 3 * n, &pool_pts) : NULL);
  int* const work = ((EXIT_SUCCESS == result && 0 < n)
    ? (int*)internal_libxs_scratch_malloc(sizeof(int) * (3 * (size_t)n + 1), &pool_work) : NULL);
  libxs_kdtree_node_t* const tree = ((EXIT_SUCCESS == result && 0 < n)
    ? (libxs_kdtree_node_t*)internal_libxs_scratch_malloc(sizeof(libxs_kdtree_node_t) * (2 * (size_t)n - 1), &pool_tree)
    : NULL);
  if (EXIT_SUCCESS == result && 0 < n && (NULL == pts || NULL == work || NULL == tree)) result = EXIT_FAILURE;
  if (EXIT_SUCCESS == result && 0 < n) {
    int *const idx = work, *const assign = work + n, *const start = work + 2 * n, nleaves;
    internal_libxs_kdtree_bvh_t ctx;
    libxs_kdtree_config_t config;
    ctx.box = box;
    for (i = 0; i < n; ++i) { /* centers of the boxes */
      for (j = 0; j < 3; ++j) pts[3 * i + j] = 0.5 * ((double)box[6 * i + j] + box[6 * i + 3 + j]);
      idx[i] = i;
    }
    memset(&config, 0, sizeof(config));
    config.split = internal_libxs_kdtree_sah;
    config.ctx = &ctx;
    config.nodes = tree;
    config.min_leaf = leaf;
    nleaves = libxs_kdtree_partition(pts, idx, n, 3, 3, assign, &config);
    nn = 2 * nleaves - 1;
    memset(start, 0, sizeof(int) * (nleaves + 1)); /* boxes grouped by leaf */
    for (i = 0; i < n; ++i) ++start[assign[i] + 1];
    for (i = 0; i < nleaves; ++i) start[i + 1] += start[i];
    for (i = 0; i < n; ++i) items[start[assign[i]]++] = i;
    for (i = nleaves; 0 < i; --i) start[i] = start[i - 1]; /* filling advanced each start to the next leaf's */
    start[0] = 0;
    for (j = 0; j < 8; ++j) node[j] = -1; /* root: nothing after it */
    for (i = 0; i < nn; ++i) { /* preorder: the nodes after a node's subtree are known before its children's */
      int* const x = node + LIBXS_KDTREE_BVH * i;
      if (0 <= tree[i].dim) { /* left child next, the right one at next */
        const int left = i + 1, right = tree[i].next;
        for (j = 0; j < 8; ++j) { /* a ray of negative direction along the axis enters the right child first */
          const int nearer = (((j >> tree[i].dim) & 1) ? right : left), farther = (left + right) - nearer;
          node[LIBXS_KDTREE_BVH * nearer + j] = farther;
          node[LIBXS_KDTREE_BVH * farther + j] = x[j];
        }
        x[8] = x[9] = 0;
        x[10] = tree[i].dim;
        x[11] = right;
      }
      else {
        x[8] = start[tree[i].next];
        x[9] = start[tree[i].next + 1] - start[tree[i].next];
        x[10] = x[11] = -1;
      }
    }
    for (i = nn - 1; 0 <= i; --i) { /* boxes bottom-up: children follow their parent */
      float* const b = nodebox + 6 * i;
      const int* const x = node + LIBXS_KDTREE_BVH * i;
      if (0 <= tree[i].dim) {
        const float *const l = b + 6, *const r = nodebox + 6 * tree[i].next;
        for (j = 0; j < 3; ++j) {
          b[j] = LIBXS_MIN(l[j], r[j]);
          b[3 + j] = LIBXS_MAX(l[3 + j], r[3 + j]);
        }
      }
      else {
        int k;
        for (j = 0; j < 3; ++j) {
          b[j] = box[6 * items[x[8]] + j];
          b[3 + j] = box[6 * items[x[8]] + 3 + j];
        }
        for (k = x[8] + 1; k < x[8] + x[9]; ++k) {
          const float* const a = box + 6 * items[k];
          for (j = 0; j < 3; ++j) {
            b[j] = LIBXS_MIN(b[j], a[j]);
            b[3 + j] = LIBXS_MAX(b[3 + j], a[3 + j]);
          }
        }
      }
    }
  }
  internal_libxs_scratch_free(tree, pool_tree);
  internal_libxs_scratch_free(work, pool_work);
  internal_libxs_scratch_free(pts, pool_pts);
  if (NULL != nnodes) *nnodes = (EXIT_SUCCESS == result ? nn : 0);
  return result;
}


/* Bits that a value needs (zero for zero). */
LIBXS_API_INLINE int internal_libxs_kdtree_nbits(unsigned int value)
{
  int result = 0;
  for (; 0 != value; value >>= 1) ++result;
  return result;
}


/* Writes the w low bits of value at bit pos of words (zero there before), least significant bit first. */
LIBXS_API_INLINE void internal_libxs_kdtree_put(unsigned int words[], size_t pos, unsigned int value, int w)
{
  const uint64_t v = (uint64_t)(32 > w ? (value & ((1u << w) - 1)) : value) << (pos & 31);
  words[pos >> 5] |= (unsigned int)v;
  if (32 < (int)(pos & 31) + w) words[(pos >> 5) + 1] |= (unsigned int)(v >> 32);
}


LIBXS_API size_t libxs_kdtree_bvh_pack(unsigned int packed[], unsigned short qbox[],
  const int node[], const float nodebox[], int nnodes, int nitems)
{
  size_t result = 0;
  if (NULL != node && NULL != nodebox && 0 < nnodes && 0 < nitems) {
    int maxcount = 0, i, j;
    for (i = 0; i < nnodes; ++i) maxcount = LIBXS_MAX(maxcount, node[LIBXS_KDTREE_BVH * i + 9]);
    {
      const int wn = LIBXS_MAX(internal_libxs_kdtree_nbits((unsigned int)nnodes), 1);
      const int wc = LIBXS_MAX(internal_libxs_kdtree_nbits((unsigned int)maxcount), 1);
      const int ws = LIBXS_MAX(internal_libxs_kdtree_nbits((unsigned int)(nitems - 1)), 2);
      const size_t nb = 8 * (size_t)wn + wc + ws;
      result = LIBXS_KDTREE_PACK + (nb * nnodes + 31) / 32 + 1; /* a spare word: a field is read as two words */
      if (NULL != packed && NULL != qbox) {
        unsigned int* const bits = packed + LIBXS_KDTREE_PACK;
        float origin[3], cell[3], umin[3], umax[3];
        double m = 0, delta;
        for (j = 0; j < 3; ++j) { /* union of the boxes: the root's box, or of all roots in a forest */
          umin[j] = nodebox[j];
          umax[j] = nodebox[3 + j];
          for (i = 1; i < nnodes; ++i) {
            umin[j] = LIBXS_MIN(umin[j], nodebox[6 * i + j]);
            umax[j] = LIBXS_MAX(umax[j], nodebox[6 * i + 3 + j]);
          }
          m = LIBXS_MAX(m, LIBXS_MAX(fabs((double)umin[j]), fabs((double)umax[j])));
        }
        delta = 4.0 * m / (1 << 23); /* rounding of origin + value * cell in single precision, either way it is evaluated */
        for (j = 0; j < 3; ++j) { /* a grid of 16 bits over the union, widened by delta */
          const double c = ((double)umax[j] - umin[j] + 2 * delta) / 65534;
          origin[j] = umin[j];
          cell[j] = (float)c;
          if ((double)cell[j] < c) cell[j] *= 1.0f + 1.0f / (1 << 22);
        }
        memset(packed, 0, sizeof(unsigned int) * result);
        packed[0] = (unsigned int)nnodes;
        packed[1] = (unsigned int)(wn | (wc << 8) | (ws << 16));
        memcpy(packed + 2, origin, sizeof(origin));
        memcpy(packed + 5, cell, sizeof(cell));
        for (i = 0; i < nnodes; ++i) {
          const int* const x = node + LIBXS_KDTREE_BVH * i;
          const size_t pos = nb * i;
          for (j = 0; j < 8; ++j) {
            internal_libxs_kdtree_put(bits, pos + (size_t)wn * j, (unsigned int)(0 <= x[j] ? x[j] : nnodes), wn);
          }
          internal_libxs_kdtree_put(bits, pos + 8 * (size_t)wn, (unsigned int)x[9], wc);
          internal_libxs_kdtree_put(bits, pos + 8 * (size_t)wn + wc, (unsigned int)(0 < x[9] ? x[8] : x[10]), ws);
          for (j = 0; j < 3; ++j) { /* rounded outward */
            const double lo = (double)nodebox[6 * i + j] - origin[j] - delta;
            const double hi = (double)nodebox[6 * i + 3 + j] - origin[j] + delta;
            const double a = (0 < cell[j] ? floor(lo / cell[j]) : 0), b = (0 < cell[j] ? ceil(hi / cell[j]) : 0);
            qbox[6 * i + j] = (unsigned short)LIBXS_CLMP(a, 0, 65535);
            qbox[6 * i + 3 + j] = (unsigned short)LIBXS_CLMP(b, 0, 65535);
          }
        }
      }
    }
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_kdtree_find(
  const internal_libxs_kdtree_ctx_t* ctx,
  int lo, int hi, int depth, double best_d2, int best_idx)
{
  int result = best_idx;
  if (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    const int k = depth % ctx->ndims;
    const int pi = ctx->idx[mid];
    if (NULL == ctx->used || 0 == ctx->used[pi]) {
      double d2 = 0;
      int dd;
      for (dd = 0; dd < ctx->ndims; ++dd) {
        const double d = ctx->pts[(size_t)pi * ctx->stride + dd] - ctx->query[dd];
        d2 += d * d;
      }
      if (d2 <= best_d2) { best_d2 = d2; result = pi; }
    }
    {
      const double split = ctx->pts[(size_t)pi * ctx->stride + k];
      const double dist = ctx->query[k] - split;
      int near_lo, near_hi, far_lo, far_hi, cand;
      if (dist <= 0) {
        near_lo = lo; near_hi = mid; far_lo = mid + 1; far_hi = hi;
      }
      else {
        near_lo = mid + 1; near_hi = hi; far_lo = lo; far_hi = mid;
      }
      cand = internal_libxs_kdtree_find(
        ctx, near_lo, near_hi, depth + 1, best_d2, result);
      if (cand >= 0) {
        double cd2 = 0;
        int dd;
        for (dd = 0; dd < ctx->ndims; ++dd) {
          const double d = ctx->pts[(size_t)cand * ctx->stride + dd] - ctx->query[dd];
          cd2 += d * d;
        }
        if (cd2 <= best_d2) { best_d2 = cd2; result = cand; }
      }
      if (dist * dist < best_d2) {
        cand = internal_libxs_kdtree_find(
          ctx, far_lo, far_hi, depth + 1, best_d2, result);
        if (cand >= 0) result = cand;
      }
    }
  }
  return result;
}


LIBXS_API int libxs_kdtree_nearest(
  const double* pts, const int* idx, const unsigned char* used,
  int n, int ndims, int stride, const double* query, double max_dist2)
{
  int result = -1;
  if (NULL != pts && NULL != idx && NULL != query && 0 < n && 0 < ndims) {
    if (2 == ndims && 2 == stride) {
      result = internal_libxs_kdtree2d_nearest_entry(
        pts, idx, used, n, query[0], query[1], max_dist2);
    }
    else {
      internal_libxs_kdtree_ctx_t ctx;
      ctx.pts = pts; ctx.idx = idx; ctx.used = used;
      ctx.query = query; ctx.ndims = ndims; ctx.stride = stride;
      result = internal_libxs_kdtree_find(&ctx, 0, n, 0, max_dist2, -1);
    }
  }
  return result;
}


/**
 * Offer one point to the running k-best set, which is kept sorted ascending so
 * the worst member is always last and the caller receives an ordered result
 * without a second pass.  k is small in practice, so an insertion costs less
 * than maintaining a heap. Equal distances order by index, which is what a scan
 * in index order keeps: the tree meets points in its own order, and admitting
 * them as met returned other points than the scan wherever distances tied.
 */
LIBXS_API_INLINE void internal_libxs_kdtree_knn_add(
  internal_libxs_kdtree_knn_ctx_t* ctx, int pi)
{
  double d2 = 0;
  int dd;
  for (dd = 0; dd < ctx->ndims; ++dd) {
    const double d = ctx->pts[(size_t)pi * ctx->stride + dd] - ctx->query[dd];
    d2 += d * d;
  }
  if (d2 <= ctx->max_dist2
    && (ctx->count < ctx->k || d2 < ctx->out_dist2[ctx->count - 1]
      || (d2 == ctx->out_dist2[ctx->count - 1] && pi < ctx->out_idx[ctx->count - 1])))
  {
    int at = (ctx->count < ctx->k) ? ctx->count++ : (ctx->k - 1);
    while (0 < at && (ctx->out_dist2[at - 1] > d2
      || (ctx->out_dist2[at - 1] == d2 && ctx->out_idx[at - 1] > pi)))
    {
      ctx->out_dist2[at] = ctx->out_dist2[at - 1];
      ctx->out_idx[at] = ctx->out_idx[at - 1];
      --at;
    }
    ctx->out_dist2[at] = d2;
    ctx->out_idx[at] = pi;
  }
}


/**
 * Same traversal as internal_libxs_kdtree_find: idx[mid] is the pivot for this
 * node and the subtrees are [lo,mid) and [mid+1,hi).  The far side is entered
 * only while the k-best set is short or the split plane is no farther than its
 * worst member, which is what makes the search exact rather than approximate.
 * A plane exactly as far is entered too: a point on it ties with the worst
 * member and takes its place where its index is smaller.
 */
LIBXS_API_INLINE void internal_libxs_kdtree_knn_visit(
  internal_libxs_kdtree_knn_ctx_t* ctx, int lo, int hi, int depth)
{
  if (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    const int pi = ctx->idx[mid];
    const int kd = depth % ctx->ndims;
    double dist;
    int near_lo, near_hi, far_lo, far_hi;
    if (NULL == ctx->used || 0 == ctx->used[pi]) {
      internal_libxs_kdtree_knn_add(ctx, pi);
    }
    dist = ctx->query[kd] - ctx->pts[(size_t)pi * ctx->stride + kd];
    if (dist <= 0) {
      near_lo = lo; near_hi = mid; far_lo = mid + 1; far_hi = hi;
    }
    else {
      near_lo = mid + 1; near_hi = hi; far_lo = lo; far_hi = mid;
    }
    internal_libxs_kdtree_knn_visit(ctx, near_lo, near_hi, depth + 1);
    if (ctx->count < ctx->k || dist * dist <= ctx->out_dist2[ctx->count - 1]) {
      internal_libxs_kdtree_knn_visit(ctx, far_lo, far_hi, depth + 1);
    }
  }
}


LIBXS_API int libxs_kdtree_knearest(
  const double* pts, const int* idx, const unsigned char* used,
  int n, int ndims, int stride, const double* query, double max_dist2,
  int out_idx[], double out_dist2[], int k)
{
  int result = 0;
  if (NULL != pts && NULL != idx && NULL != query && NULL != out_idx
    && NULL != out_dist2 && 0 < n && 0 < ndims && 0 < k)
  {
    internal_libxs_kdtree_knn_ctx_t ctx;
    ctx.pts = pts; ctx.idx = idx; ctx.used = used; ctx.query = query;
    ctx.out_idx = out_idx; ctx.out_dist2 = out_dist2;
    ctx.max_dist2 = max_dist2;
    ctx.ndims = ndims; ctx.stride = stride; ctx.k = k; ctx.count = 0;
    internal_libxs_kdtree_knn_visit(&ctx, 0, n, 0);
    result = ctx.count;
  }
  return result;
}


LIBXS_API_INLINE void internal_libxs_kdtree_bbf_push(internal_libxs_kdtree_bbf_t* heap, int* size,
  double bound, int lo, int hi, int depth)
{
  int i = (*size)++;
  while (0 < i && bound < heap[(i - 1) / 2].bound) {
    heap[i] = heap[(i - 1) / 2];
    i = (i - 1) / 2;
  }
  heap[i].bound = bound;
  heap[i].lo = lo;
  heap[i].hi = hi;
  heap[i].depth = depth;
}


LIBXS_API_INLINE internal_libxs_kdtree_bbf_t internal_libxs_kdtree_bbf_pop(
  internal_libxs_kdtree_bbf_t* heap, int* size)
{
  const internal_libxs_kdtree_bbf_t result = heap[0], last = heap[--(*size)];
  int i = 0, c;
  for (c = 1; c < *size; c = 2 * i + 1) {
    if (c + 1 < *size && heap[c + 1].bound < heap[c].bound) ++c;
    if (last.bound <= heap[c].bound) break;
    heap[i] = heap[c];
    i = c;
  }
  if (0 < *size) heap[i] = last;
  return result;
}


LIBXS_API int libxs_kdtree_knearest_budget(
  const double* pts, const int* idx, const unsigned char* used,
  int n, int ndims, int stride, const double* query, double max_dist2,
  int out_idx[], double out_dist2[], int k, int budget)
{
  int result = 0;
  if (NULL != pts && NULL != idx && NULL != query && NULL != out_idx
    && NULL != out_dist2 && 0 < n && 0 < ndims && 0 < k)
  {
    /* every point examined adds at most one subtree: the bound or n (no budget) plus the root */
    const int cap = ((0 < budget && budget < n) ? budget : n) + 1;
    int pool = 0, size = 0, examined = 0;
    internal_libxs_kdtree_bbf_t *const heap = (internal_libxs_kdtree_bbf_t*)internal_libxs_scratch_malloc(
      (size_t)cap * sizeof(internal_libxs_kdtree_bbf_t), &pool);
    internal_libxs_kdtree_knn_ctx_t ctx;
    ctx.pts = pts; ctx.idx = idx; ctx.used = used; ctx.query = query;
    ctx.out_idx = out_idx; ctx.out_dist2 = out_dist2;
    ctx.max_dist2 = max_dist2;
    ctx.ndims = ndims; ctx.stride = stride; ctx.k = k; ctx.count = 0;
    if (NULL != heap) internal_libxs_kdtree_bbf_push(heap, &size, 0, 0, n, 0);
    while (0 < size && (0 >= budget || examined < budget)) {
      const internal_libxs_kdtree_bbf_t node = internal_libxs_kdtree_bbf_pop(heap, &size);
      int lo = node.lo, hi = node.hi, depth = node.depth;
      /* the nearest subtree waiting holds no nearer point and no tie: exact from here on */
      if (node.bound > max_dist2 || (ctx.count == k && node.bound > out_dist2[k - 1])) break;
      while (lo < hi && (0 >= budget || examined < budget)) { /* down the near side */
        const int mid = lo + (hi - lo) / 2, pi = idx[mid], kd = depth % ndims;
        const double dist = query[kd] - pts[(size_t)pi * stride + kd];
        const double far = LIBXS_MAX(node.bound, dist * dist);
        if (NULL == used || 0 == used[pi]) internal_libxs_kdtree_knn_add(&ctx, pi);
        ++examined;
        if (dist <= 0) { /* far: [mid+1,hi) */
          if (mid + 1 < hi && far <= max_dist2 && (ctx.count < k || far <= out_dist2[k - 1])) {
            internal_libxs_kdtree_bbf_push(heap, &size, far, mid + 1, hi, depth + 1);
          }
          hi = mid;
        }
        else { /* far: [lo,mid) */
          if (lo < mid && far <= max_dist2 && (ctx.count < k || far <= out_dist2[k - 1])) {
            internal_libxs_kdtree_bbf_push(heap, &size, far, lo, mid, depth + 1);
          }
          lo = mid + 1;
        }
        ++depth;
      }
    }
    internal_libxs_scratch_free(heap, pool);
    result = ctx.count;
  }
  return result;
}


/* idx[mid] is the pivot and the subtrees are [lo,mid) and [mid+1,hi), as for the searches above. */
LIBXS_API_INLINE void internal_libxs_kdtree_walk(
  internal_libxs_kdtree_walk_t* ctx, int lo, int hi, int depth)
{
  if (lo < hi && 0 <= ctx->bound) {
    const int mid = lo + (hi - lo) / 2;
    const int pi = ctx->idx[mid];
    const int kd = depth % ctx->ndims;
    const double dist = ctx->query[kd] - ctx->pts[(size_t)pi * ctx->stride + kd];
    int near_lo, near_hi, far_lo, far_hi;
    ctx->bound = ctx->visit(pi, ctx->bound, ctx->data);
    ++ctx->count;
    if (dist <= 0) {
      near_lo = lo; near_hi = mid; far_lo = mid + 1; far_hi = hi;
    }
    else {
      near_lo = mid + 1; near_hi = hi; far_lo = lo; far_hi = mid;
    }
    internal_libxs_kdtree_walk(ctx, near_lo, near_hi, depth + 1);
    if (dist * dist <= ctx->bound) {
      internal_libxs_kdtree_walk(ctx, far_lo, far_hi, depth + 1);
    }
  }
}


LIBXS_API int libxs_kdtree_visit(
  const double* pts, const int* idx, int n, int ndims, int stride,
  const double* query, double max_dist2, libxs_kdtree_visit_t visit, void* ctx)
{
  int result = 0;
  if (NULL != pts && NULL != idx && NULL != query && NULL != visit
    && 0 < n && 0 < ndims)
  {
    internal_libxs_kdtree_walk_t walk;
    walk.pts = pts; walk.idx = idx; walk.query = query;
    walk.visit = visit; walk.data = ctx; walk.bound = max_dist2;
    walk.ndims = ndims; walk.stride = stride; walk.count = 0;
    internal_libxs_kdtree_walk(&walk, 0, n, 0);
    result = walk.count;
  }
  return result;
}
