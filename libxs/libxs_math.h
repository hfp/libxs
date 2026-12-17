/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef LIBXS_MATH_H
#define LIBXS_MATH_H

#include "libxs.h"

/**
 * Maximum derivative order for polynomial fingerprints.
 * Orders 0..LIBXS_FPRINT_MAXORDER correspond to value, slope,
 * curvature, and higher structural features.
 */
#if !defined(LIBXS_FPRINT_MAXORDER)
# define LIBXS_FPRINT_MAXORDER 8
#endif

/**
 * Largest input of libxs_fprint_bernstein computed exactly (O(n^2) per
 * order); above, negligible weights are skipped (O(n^1.5) per order).
 */
#if !defined(LIBXS_FPRINT_BANDED)
# define LIBXS_FPRINT_BANDED 1024
#endif


/**
 * Structure of differences with matrix norms according
 * to http://www.netlib.org/lapack/lug/node75.html).
 */
LIBXS_EXTERN_C typedef struct libxs_matdiff_t {
  /** One-norm */         double norm1_abs, norm1_rel;
  /** Infinity-norm */    double normi_abs, normi_rel;
  /** Froebenius-norm */  double normf_rel;
  /** Froebenius-norm relative to the operands, zero unless libxs_matdiff_opnorm set it. */
  double normf_op;
  /** Maximum difference, L2-norm (absolute and relative), and R-squared. */
  double linf_abs, linf_rel, l2_abs, l2_rel, rsq;
  /** Statistics: sum/l1, min., max., arith. avg., and variance. */
  double l1_ref, min_ref, max_ref, avg_ref, var_ref;
  /** Statistics: sum/l1, min., max., arith. avg., and variance. */
  double l1_tst, min_tst, max_tst, avg_tst, var_tst;
  /** Diagonal statistics: min and max of diagonal elements. */
  double diag_min_ref, diag_max_ref, diag_min_tst, diag_max_tst;
  /** Values(v_ref, v_tst) and location(m, n) of largest linf_abs. */
  double v_ref, v_tst;
  /** Componentwise grade, zero unless libxs_matdiff_grade drove this info. */
  double grade;
  /** Cumulative weight for online mean. */
  double w;
  /**
   * If r is non-zero (i is not negative), values (v_ref, v_tst),
   * and the location (m, n) stem from the i-th reduction
   * (r calls of libxs_matdiff_reduce) of the largest
   * difference (libxs_matdiff_epsilon).
   */
  int m, n, i, r;
} libxs_matdiff_t;

/** Golden Section Search option flags (ORable). */
typedef enum libxs_gss_flags_t {
  LIBXS_GSS_DEFAULT        = 0,
  LIBXS_GSS_EVAL_ENDPOINTS = 1
} libxs_gss_flags_t;

/** Golden Section Search result flags (ORable). */
typedef enum libxs_gss_status_t {
  LIBXS_GSS_STATUS_DEFAULT      = 0,
  LIBXS_GSS_STATUS_ENDPOINT_MIN = 1,
  LIBXS_GSS_STATUS_FLAT_MIN     = 2,
  LIBXS_GSS_STATUS_LEFT_REFINED = 4,
  LIBXS_GSS_STATUS_MAXITER      = 8,
  LIBXS_GSS_STATUS_NO_BRACKET   = 16
} libxs_gss_status_t;

/** Golden Section Search diagnostics. */
LIBXS_EXTERN_C typedef struct libxs_gss_info_t {
  /** Consistency score for a single valley. */
  double unimodality;
  /** Final minimizer and value. */
  double xmin, fmin;
  /** Final bracket. */
  double x0, x1;
  /** Function evaluations performed. */
  int evaluations;
  /** Iterations performed. */
  int iterations;
  /** ORed libxs_gss_status_t values. */
  int status;
} libxs_gss_info_t;

/** Polynomial fingerprint: per-derivative-order norms. */
LIBXS_EXTERN_C typedef struct libxs_fprint_t {
  /** Per-order L2 norm (k = 0..order). */
  double l2[LIBXS_FPRINT_MAXORDER + 1];
  /** Per-order L1 norm (sum of absolute values). */
  double l1[LIBXS_FPRINT_MAXORDER + 1];
  /** Per-order Linf (max absolute value). */
  double linf[LIBXS_FPRINT_MAXORDER + 1];
  /** Per-order signed mean (sum / count, preserves sign and phase). */
  double mean[LIBXS_FPRINT_MAXORDER + 1];
  /** Streaming accumulators (un-normalized): sum of squares per order. */
  double acc_sq[LIBXS_FPRINT_MAXORDER + 1];
  /** Streaming accumulators: sum of absolute values per order. */
  double acc_abs[LIBXS_FPRINT_MAXORDER + 1];
  /** Streaming accumulators: signed sum per order. */
  double acc_sum[LIBXS_FPRINT_MAXORDER + 1];
  /** Tail values at each derivative level for junction bridging. */
  double tail[LIBXS_FPRINT_MAXORDER + 1];
  /** First difference at each derivative level (see libxs_fprint_quad). */
  double head[LIBXS_FPRINT_MAXORDER + 1];
  /** Derivative norms of the Bernstein approximant (LIBXS_FPRINT_WITH_BERNSTEIN). */
  double bernstein[LIBXS_FPRINT_MAXORDER + 1];
  /** Derivative orders used and original data length. */
  int order, n;
  /** Number of difference values accumulated per order. */
  int nk[LIBXS_FPRINT_MAXORDER + 1];
  /** Orders held in bernstein (0: not requested or not available). */
  int nbernstein;
  /** Discovered or given data type. */
  libxs_data_t datatype;
} libxs_fprint_t;

typedef enum libxs_fprint_flags_t {
  LIBXS_FPRINT_DEFAULT  = 0,
  LIBXS_FPRINT_SORT     = 1,
  LIBXS_FPRINT_AUTOCORR = 2,
  LIBXS_FPRINT_PERAXIS  = 4,
  LIBXS_FPRINT_WITH_BERNSTEIN = 8
} libxs_fprint_flags_t;

/** BF16 storage type (raw uint16_t encoding: 1 sign + 8 exponent + 7 fraction). */
typedef uint16_t libxs_bf16_t;

/** IEEE FP16 storage type (raw uint16_t encoding: 1 sign + 5 exponent + 10 fraction). */
typedef uint16_t libxs_f16_t;


/**
 * Utility function to calculate a collection of scalar differences between two matrices (libxs_matdiff_t).
 * The location (m, n) of the largest difference (linf_abs) is recorded (also in case of NaN). In case of NaN,
 * differences are set to infinity. If no difference is discovered, the location (m, n) is negative (OOB).
 * The return value does not judge the difference (norm) between reference and test data, but is about
 * missing support for the requested data-type or otherwise invalid input.
 */
LIBXS_API int libxs_matdiff(libxs_matdiff_t* info,
  libxs_data_t datatype, int m, int n, const void* ref, const void* tst,
  const int* ldref, const int* ldtst);

/**
 * Alternative driver: everything libxs_matdiff calculates, plus the componentwise grade,
 * which libxs_matdiff leaves zero. The grade is the largest |ref - tst| in units of the
 * exact result's own magnitude, max |ref - tst| / (u * bound) with u the unit roundoff of
 * the datatype. The caller supplies bound, the elementwise upper bound on the exact result:
 * for a GEMM that is |alpha||A||B| + |beta||C|, which needs a product and therefore stays
 * with the caller. A grade at or below f(K) is what a componentwise-stable implementation may
 * show, K being the number of terms summed (the GEMM's inner dimension, not the output width)
 * and f at most linear; the criterion is that of the graded BLAS accuracy tests. The grade
 * itself is dimensionless, in units of roundoff, so the threshold stays with the caller.
 * Prefer it over a fixed threshold on libxs_matdiff_epsilon when the question is whether a
 * result is as accurate as an algorithm claims: an absolute margin has to be loose enough for
 * the worst-scaled entry, so it admits results that are inaccurate but not broken. Note that
 * rsq answers neither question: it saturates at 1 unless the output degenerates.
 * A grade is a maximum over per-element ratios, so it cannot be recovered afterwards from
 * separately reduced scalars, which is why the bound is taken here rather than later.
 * libxs_matdiff_reduce carries the grade like any other member; libxs_matdiff_combine zeroes
 * it along with the other element-wise members. F64, F32, C64, and C32: for complex data, the
 * difference is the modulus of the complex difference, and bound is real (of the same precision,
 * ldbnd in its elements). A datatype that cannot be graded is reported rather than silently left
 * ungraded.
 */
LIBXS_API int libxs_matdiff_grade(libxs_matdiff_t* info,
  libxs_data_t datatype, int m, int n, const void* ref, const void* tst, const void* bound,
  const int* ldref, const int* ldtst, const int* ldbnd);

/**
 * Combine absolute and relative norms into a value which can be used to check against a margin.
 * A file or directory path given per environment variable LIBXS_MATDIFF=/path/to/file stores
 * the epsilon (followed by a line-break), which can be used to calibrate margins of a test case.
 * LIBXS_MATDIFF can carry optional space-separated arguments used to amend the file entry.
 */
LIBXS_API double libxs_matdiff_epsilon(const libxs_matdiff_t* input);

/**
 * Relates the difference to the operands of the reference: normf_op = l2_abs / opnorm.
 * normf_rel divides by the result, which cancellation can make small however accurate the
 * result is; the operands do not cancel. For a GEMM, opnorm is
 * |alpha| ||A||_F ||B||_F + |beta| ||C||_F (C before the call), and a normwise-stable result
 * shows normf_op at or below f(K) * u, u the unit roundoff and K the inner dimension: the
 * normwise counterpart of the grade (libxs_matdiff_grade), without a product. The operand
 * norms stay with the caller. Call it per difference, before libxs_matdiff_reduce, which
 * keeps the largest normf_op. A non-positive opnorm leaves zero for no difference, and
 * infinity otherwise.
 */
LIBXS_API void libxs_matdiff_opnorm(libxs_matdiff_t* info, double opnorm);

/**
 * Combine two single-matrix infos (each from libxs_matdiff with ref=NULL)
 * into a meta-diff. Output supplies the "reference" side and input the
 * "test" side. Per-side statistics (l1, min, max, avg, var) are exact.
 * Difference norms are summary bounds:
 *   linf_abs = |avg_ref - avg_tst| (mean shift),
 *   l2_abs   = sqrt(var_ref + var_tst) (statistical bound).
 * Element-wise norms (norm1, normi, normf_rel) are set to zero.
 * No-op if neither side is a single-matrix info.
 * Returns EXIT_FAILURE if input is not a single-matrix info.
 */
LIBXS_API int libxs_matdiff_combine(libxs_matdiff_t* output, const libxs_matdiff_t* input);
/**
 * Reduces input into output such that the difference is maintained or increased (max function).
 * The very first (initial) output should be zeroed (libxs_matdiff_clear).
 */
LIBXS_API void libxs_matdiff_reduce(libxs_matdiff_t* output, const libxs_matdiff_t* input);
/** Clears the given info-structure, e.g., for the initial reduction-value (libxs_matdiff_reduce). */
LIBXS_API void libxs_matdiff_clear(libxs_matdiff_t* info);

/**
 * Necessary condition for positive definiteness: all diagonal elements are positive.
 * Checks the test-side diagonal (tst); for single-matrix info (ref=NULL) the matrix
 * is on the tst-side after the internal swap. Returns the smallest diagonal element
 * (positive means the condition holds), or zero if no diagonal data is available.
 */
LIBXS_API_INLINE double libxs_matdiff_posdef(const libxs_matdiff_t* info) {
  return (NULL != info && info->diag_min_tst <= info->diag_max_tst)
    ? info->diag_min_tst : 0;
}

/**
 * Order-independent multiset distance between a[na] and b[nb]:
 * counts elements that cannot be matched within the given tolerance.
 * Two elements match if their absolute difference does not exceed tol.
 * The distance satisfies metric properties (symmetry, non-negativity,
 * identity of indiscernibles). Complex types use modulus for comparison.
 */
LIBXS_API int libxs_setdiff(
  libxs_data_t datatype, const void* a, int na,
  const void* b, int nb, double tol);

/**
 * Minimize the multiset distance (libxs_setdiff) over all tolerances
 * by bisecting for the left edge of the lowest step (libxs_bisect_min).
 * Returns the minimum unmatched count; *tol optionally receives the
 * smallest tolerance achieving this minimum (may be NULL).
 * Supported types: F64, F32, C64, C32 (not integer types).
 */
LIBXS_API int libxs_setdiff_min(
  libxs_data_t datatype, const void* a, int na,
  const void* b, int nb, double* tol);

/**
 * Polynomial fingerprint for n-dimensional data.
 * For 1-D data, builds per-derivative-order norms (L2, L1, Linf)
 * normalized to the unit interval [0,1] so that fingerprints of
 * different lengths are directly comparable.
 * stride[] gives the element step for each dimension (NULL: contiguous,
 * i.e., stride[0]=1, stride[k]=product of shape[0..k-1]).
 * Order is clamped to min(order, extent-1, LIBXS_FPRINT_MAXORDER).
 * Supported types: F64, F32 (integer types are promoted).
 *
 * axis:   dimension index, only used when LIBXS_FPRINT_PERAXIS is set.
 * smooth: box-filter radius applied before differencing (0 = off).
 * flags:  bitwise OR of LIBXS_FPRINT_SORT, LIBXS_FPRINT_AUTOCORR,
 *         LIBXS_FPRINT_PERAXIS, and LIBXS_FPRINT_WITH_BERNSTEIN (1-D only:
 *         also stores the libxs_fprint_bernstein norms of the samples
 *         as differenced, at the cost of that call).
 * Default (axis=0, smooth=0, flags=0) gives hierarchical mode.
 */
LIBXS_API int libxs_fprint(libxs_fprint_t* info,
  libxs_data_t datatype, const void* data,
  int ndims, const size_t shape[], const size_t stride[],
  int order, int axis, int smooth, unsigned int flags);

/**
 * Streaming (partial/incremental) fingerprint accumulation.
 * First call: pass a zeroed info with order set to desired maximum.
 * Subsequent calls: pass the same info with the next chunk of data.
 * Each call updates the accumulators (acc_sq, acc_abs, acc_sum, linf)
 * and maintains tail values for exact junction differences.
 * The normalized fields (l2, l1, mean) are updated after each call
 * so that libxs_fprint_diff can be used at any point.
 * Only 1-D contiguous data is supported (ndims=1, stride=NULL).
 */
LIBXS_API int libxs_fprint_partial(libxs_fprint_t* info,
  libxs_data_t datatype, const void* data, int n, int order);

/**
 * Approximate merge of two finalized fingerprints.
 * Combines a and b into output using length-weighted statistics:
 *   l2  = sqrt((a.acc_sq + b.acc_sq) / (na + nb - 1))
 *   l1  = (a.acc_abs + b.acc_abs) / (na + nb - 1)
 *   mean = (a.acc_sum + b.acc_sum) / (na + nb - k)
 *   linf = max(a.linf, b.linf)
 * Junction derivatives are not recomputed (error ~ order/min(na,nb)).
 * If accumulators are not populated (legacy fprint), falls back to
 * weighted-average approximation using the normalized fields.
 */
LIBXS_API int libxs_fprint_join(libxs_fprint_t* output,
  const libxs_fprint_t* a, const libxs_fprint_t* b);

/**
 * Weighted Sobolev distance between two fingerprints:
 *   d = sqrt(sum_k w_k * [(a->l2[k] - b->l2[k])^2
 *                        + (a->mean[k] - b->mean[k])^2]),
 * plus w_k * (a->bernstein[k] - b->bernstein[k])^2 for the orders both
 * fingerprints hold (LIBXS_FPRINT_WITH_BERNSTEIN).
 * The signed mean breaks collisions from negation and reflection.
 * The number of orders used is min(a->order, b->order) + 1.
 * If weights is NULL, default weights w_k = 1/(k!) are used.
 */
LIBXS_API double libxs_fprint_diff(
  const libxs_fprint_t* a, const libxs_fprint_t* b,
  const double weights[]);

/**
 * L2 norm and signed mean of order k as integrals over the unit interval:
 * the first and the last difference weigh (k+1)/2 instead of one, which is
 * the trapezoid rule at order zero and leaves order one as it is. Either
 * output may be NULL. The stored l2 and mean are sums over the n-k
 * differences and cover a length of 1-(k-1)/(n-1).
 * Per-axis fingerprints yield the norm over all lines and the mean of
 * all lines (trapezoid weights across the lines).
 * Returns EXIT_FAILURE if the order is not held.
 */
LIBXS_API int libxs_fprint_quad(const libxs_fprint_t* info, int k,
  double* l2, double* mean);

/**
 * Distance in units of the resolution error: root mean square over the
 * orders k = 0..min(a->order, b->order)-2 of the differences of the
 * libxs_fprint_quad norms and means, each divided by
 *   e_k = (ha^2 + hb^2)/12 * (n_{k+1}^2 / n_k + (1 + k/2) * n_{k+2}),
 * with h = 1/(n-1) and the norms n of the smoother fingerprint (the
 * smaller of the two at orders k+1 and k+2, the larger at order k).
 * Values of order one mean agreement within the resolution error of
 * samples of one smooth function. Returns a negative value if fewer than
 * three orders are held.
 */
LIBXS_API double libxs_fprint_zdiff(
  const libxs_fprint_t* a, const libxs_fprint_t* b);

/**
 * Recover unnormalized (raw) value from a fingerprint norm at order k.
 * The fingerprint stores norms of derivatives scaled to the unit
 * interval: internally each difference divides by h = 1/(n-1),
 * so the stored value at order k is (n-1)^k times the raw
 * finite difference.  This helper undoes that scaling.
 * For k == 0, returns the value unchanged.
 */
LIBXS_API double libxs_fprint_raw(
  const libxs_fprint_t* info, int k, double value);

/**
 * Geometric-mean per-order decay ratio of a fingerprint:
 *   r = (l2[K] / l2[0])^(1/K) / (n-1), with K = order.
 * Smooth data has r << 1, uncorrelated data r between 1 and 2;
 * returns 1e30 if no ratio can be computed.
 */
LIBXS_API double libxs_fprint_decay(const libxs_fprint_t* info);

/**
 * L2 norms on [0,1] of the derivatives of the Bernstein approximant of
 * n samples, B(x) = sum_i f_i C(n-1,i) x^i (1-x)^(n-1-i):
 *   norms[k] = ||B^(k)||_L2 for k = 0..order.
 * The k-th derivative has the fingerprint's order-k differences, times
 * c = (n-1)! / ((n-1-k)! (n-1)^k) <= 1, as its Bernstein coefficients,
 * hence norms[k] <= l2[k] of libxs_fprint for any data: the ratio is a
 * roughness indicator, near one for smooth data and small for edges or
 * noise. Order is clamped to LIBXS_FPRINT_MAXORDER; orders beyond the
 * degree n-1 give zero. Exact up to LIBXS_FPRINT_BANDED samples; above,
 * weights below 1E-17 of their largest are skipped.
 * Supported types: as libxs_fprint (integer types are promoted).
 */
LIBXS_API int libxs_fprint_bernstein(double norms[], libxs_data_t datatype,
  const void* data, int n, int order);

/**
 * Exact Sobolev distance between the Bernstein approximants of two sample
 * sets of any lengths (a true metric on the data, unlike libxs_fprint_diff):
 *   dist = sqrt(sum_k weights[k] * ||(B_a - B_b)^(k)||_L2^2), k = 0..order.
 * The shorter set is degree-elevated exactly, so no cancellation occurs for
 * similar data. If weights is NULL, w_k = 1/k! as for libxs_fprint_diff.
 * Order and cost as for libxs_fprint_bernstein, plus O(n (n - m)) for the
 * elevation from m to n samples. Both sets share the given datatype.
 */
LIBXS_API int libxs_fprint_bernstein_diff(double* dist, libxs_data_t datatype,
  const void* a, int na, const void* b, int nb, int order, const double weights[]);

/**
 * Bezier curve (Bernstein form) of degree + 1 control points, dim interleaved
 * components each (e.g., dim = 3 in space): point (value, dim entries) and first
 * derivative (deriv, NULL accepted) at t. Exact at both ends; t outside [0, 1]
 * extrapolates. A tensor-product patch is a curve whose points are whole rows
 * (dim = 3 * (degree_u + 1)) in the slow direction, and degree_v + 1 curves of
 * dim = 3 in the fast direction; the libxs_bezier functions below take both.
 */
LIBXS_API int libxs_bezier_eval(double value[], double deriv[],
  const double ctrl[], int degree, int dim, double t);

/**
 * De Casteljau split at t into the control points of the pieces before (left)
 * and after (right) t, degree + 1 points each. Either output may be NULL or
 * the input itself, but they must not overlap each other.
 */
LIBXS_API int libxs_bezier_split(double left[], double right[],
  const double ctrl[], int degree, int dim, double t);

/**
 * Control points of the piece between t0 and t1 (reparametrized to [0, 1]),
 * degree + 1 points. The output may be the input itself.
 */
LIBXS_API int libxs_bezier_segment(double out[],
  const double ctrl[], int degree, int dim, double t0, double t1);

/** Degree elevation by one: degree + 2 points, the same curve. The output may be the input. */
LIBXS_API int libxs_bezier_elevate(double out[],
  const double ctrl[], int degree, int dim);

/**
 * Roots in [0, 1] of a polynomial in Bernstein form (degree + 1 coefficients),
 * in increasing order and within tol (absolute, at least the machine epsilon):
 * intervals are halved until their coefficients change sign at most once, and
 * such a root is refined (Illinois, the point of least value). Roots closer
 * than tol are one root. A root of odd multiplicity is found once, one of even
 * multiplicity may be missed (no change of sign). On entry
 * nroots is the capacity of roots, on exit the number of roots (all of them, if
 * more than fit, which fails). With roots NULL, only the number is given.
 * Fails for the zero polynomial.
 */
LIBXS_API int libxs_bezier_roots(double roots[], int* nroots,
  const double coef[], int degree, double tol);

/**
 * Angle (radians) a planar curve sweeps around point[2]: dim = 2 (x, y), or
 * dim = 3 for a rational curve (homogeneous x, y, w; all w > 0). The sum over
 * the pieces of a closed curve is 2 pi times its winding number around the
 * point. Exact up to rounding: a piece is split only while the hull of its
 * control points contains the point. Fails if the curve passes through it.
 */
LIBXS_API int libxs_bezier_angle(double* angle,
  const double ctrl[], int degree, int dim, const double point[]);

/**
 * B-spline (degree = nknots - ncontrol - 1) to Bezier form by knot insertion:
 * nseg segments over [knots[degree], knots[ncontrol]] that share their end
 * points, i.e., segment s starts at point s * degree of out, which holds
 * degree * nseg + 1 points. The knot vector may be clamped or not. Knots closer
 * than tol (relative to the parameter range) are merged. With out NULL, only
 * nseg is given (to size out). With knots NULL, the knot vector is clamped and
 * uniform.
 */
LIBXS_API int libxs_bspline_bezier(double out[], int* nseg,
  const double knots[], int nknots, const double ctrl[], int ncontrol, int dim, double tol);

/**
 * Generalized binomial coefficient C(t, k) for real-valued t:
 *   C(t, k) = t * (t-1) * ... * (t-k+1) / k!
 * Evaluates the Newton basis polynomial at position t.
 * For integer t >= k >= 0 this equals the standard binomial coefficient.
 */
LIBXS_API double libxs_binom(double t, int k);

/**
 * Squared Euclidean distance between two n-dimensional vectors.
 * Returns sum_i (a[i] - b[i])^2.
 */
LIBXS_API double libxs_dist2(const double* a, const double* b, int n);

/** Greatest common divisor (corner case: the GCD of 0 and 0 is 1). */
LIBXS_API size_t libxs_gcd(size_t a, size_t b);
/** Least common multiple. */
LIBXS_API size_t libxs_lcm(size_t a, size_t b);

/**
 * Finds the prime factorization of an unsigned integer. Factors are written to
 * num_factors_n32 in ascending order and repeated according to multiplicity,
 * e.g. 12 (= 2^2 * 3) yields [2, 2, 3]. The return value is the total number of
 * factors found (including multiplicity), which may exceed num_factors_max; only
 * the first num_factors_max factors are written to the output array
 * (num_factors_max=0 queries the count without writing any factors).
 * Returns zero if the given number is prime and unequal to two.
 */
LIBXS_API int libxs_primes_u32(unsigned int num, unsigned int num_factors_n32[], int num_factors_max);

/** Co-prime R of N such that R <= MinCo (libxs_coprime(0|1, x) == 0). */
LIBXS_API size_t libxs_coprime(size_t n, size_t minco);
/**
 * Co-prime of N selected by bias in [-1, +1].
 * bias=-1: smallest non-trivial coprime (maximum displacement).
 * bias= 0: coprime near SQRT(N) (balanced).
 * bias=+1: coprime near N/2 (near-alternation).
 * The mapping is logarithmic: target = N^((1+bias)/2).
 */
LIBXS_API size_t libxs_coprime_bias(size_t n, double bias);
/** Co-prime R of N near SQRT(N); equivalent to libxs_coprime_bias(n, 0). */
LIBXS_API_INLINE size_t libxs_coprime2(size_t n) { return libxs_coprime_bias(n, 0.0); }

/**
 * Minimizes the waste, if "a" can only be processed in multiples of "b".
 * The remainder r is such that ((i * b) % a) <= r with i := {1, ..., a}.
 * Return value of this function is (i * b) with i := {1, ..., a}.
 * Remainder and limit are considered for early-exit and relaxation.
 * If the remainder is not given (NULL), it is assumed to be zero.
 * For example: libxs_remainder(23, 8, NULL, NULL) => 184.
 */
LIBXS_API unsigned int libxs_remainder(unsigned int a, unsigned int b,
  /** Optional limit such that (i * b) <= limit or ((i * b) % a) <= r. */
  const unsigned int* limit,
  /** Optional remainder limiting ((i * b) % a) <= r. */
  const unsigned int* remainder);

/**
 * Divides the product into prime factors and selects factors such that the new product is within
 * the given limit (0/1-Knapsack problem), e.g., product=12=2*2*3 and limit=6 then result=2*3=6.
 * The limit is at least reached or exceeded with the minimal possible product (is_lower=true).
 */
LIBXS_API unsigned int libxs_product_limit(unsigned int product, unsigned int limit, int is_lower);

/* Kahan's summation returns accumulator += value and updates compensation. */
LIBXS_API double libxs_kahan_sum(double value, double* accumulator, double* compensation);

/**
 * Like libxs_kahan_sum but uses the exact libxs_two_sum transform, so the
 * compensation is recovered regardless of the magnitude of accumulator and
 * value (Kahan-Babuska/Neumaier). More robust than libxs_kahan_sum for
 * summands that are not ordered by decreasing magnitude, at about twice the
 * flops. The accumulator holds the compensated result after every call.
 */
LIBXS_API double libxs_neumaier_sum(double value, double* accumulator, double* compensation);

/**
 * Compensated summation of x[n] as if computed in twice the working
 * precision (Ogita, Rump, Oishi 2005: Sum2). Returns fl(sum(x)) with
 * relative error eps + O(gamma_n^2 * cond). No branches, no sorting.
 */
LIBXS_API double libxs_sum2(const double* x, int n);

/**
 * Like libxs_sum2 but also returns a rigorous error bound (may be NULL)
 * such that sum(x) is in [res - *err, res + *err] (Ogita et al.: Cor. 4.7).
 * The bound is computed in working precision and holds under underflow.
 */
LIBXS_API double libxs_sum2_err(const double* x, int n, double* err);

/**
 * Dot product x^T y as if computed in twice the working precision
 * (Ogita, Rump, Oishi 2005: Dot2). Returns fl(x^T y) with relative
 * error eps + 1/2 * gamma_n^2 * cond(x^T y). No branches, no sorting.
 */
LIBXS_API double libxs_dot2(const double* x, const double* y, int n);

/**
 * Like libxs_dot2 but also returns a rigorous error bound (may be NULL)
 * such that x^T y is in [res - *err, res + *err] (Ogita et al.: Dot2Err).
 * The bound is computed in working precision and holds under underflow.
 */
LIBXS_API double libxs_dot2_err(const double* x, const double* y, int n, double* err);

/**
 * Reference GEMM, C = alpha * op(A) * op(B) + beta * C (column-major, BLAS
 * semantics, trans one of 'N', 'T', 'C'), every element a compensated dot
 * product (libxs_dot2) over all of its terms, including beta * C. The result
 * is as if computed in twice the double precision and then rounded once, so it
 * can grade a GEMM implemented in working precision - which a BLAS reference
 * cannot, its own rounding error being of the size being measured. With alpha
 * other than one, alpha * AB and beta * C are combined by a second compensated
 * step, i.e., one more rounding. F64, F32, C64 and C32; single precision is
 * computed in double and rounded at the end. Serial and O(mnk): a caller grading
 * a large product passes a few rows (m=1 per row) rather than all of them.
 * Fails (EXIT_FAILURE) in a build whose compensation was optimized away rather
 * than returning an uncompensated result (see LIBXS_PRAGMA_FASTMATH_OFF).
 */
LIBXS_API int libxs_dot2_gemm(libxs_data_t datatype, char transa, char transb,
  int m, int n, int k, const void* alpha, const void* a, int lda,
  const void* b, int ldb, const void* beta, void* c, int ldc);

/**
 * Golden Section Search for the minimum of a unimodal function f on [x0, x1].
 * The function f is evaluated via a callback; context is forwarded opaquely.
 * Returns f(x*) where x* is the minimizer; *xmin optionally receives x*
 * (may be NULL). Converges when the bracket width reaches zero or maxiter
 * iterations are exhausted. The flags control endpoint evaluation; the optional
 * info receives diagnostics.
 */
LIBXS_API double libxs_gss_min(
  double (*fn)(double x, const void* data), const void* data,
  double x0, double x1, double* xmin, int maxiter,
  int flags, double ftol, libxs_gss_info_t* info);

/**
 * Bisection search for the left edge of a known minimum level on [x0, x1].
 * The caller supplies fmin, and fn(x1) is expected to reach fmin. If the
 * bracket is invalid, info->status includes LIBXS_GSS_STATUS_NO_BRACKET.
 */
LIBXS_API double libxs_bisect_min(
  double (*fn)(double x, const void* data), const void* data,
  double x0, double x1, double fmin, double* xmin, int maxiter,
  double ftol, libxs_gss_info_t* info);

/** Exact floor(sqrt(x)) by bitwise binary search (integer arithmetic). */
LIBXS_API unsigned int libxs_isqrt_u64(unsigned long long x);
/** Exact floor(sqrt(x)) by digit-by-digit shift-subtract (integer arithmetic). */
LIBXS_API unsigned int libxs_isqrt_u32(unsigned int x);
/** Based on libxs_isqrt_u32; result is factor of x. */
LIBXS_API unsigned int libxs_isqrt2_u32(unsigned int x);

/**
 * Construct a double with value 2^n by manipulating the IEEE-754 exponent
 * field directly. Valid for n in [-1022, 1023]; returns 0.0 for underflow
 * and +Inf for overflow. Subnormals (n < -1022) are flushed to zero.
 */
LIBXS_API double libxs_pow2(int n);

/**
 * Modular inverse via extended Euclidean algorithm: a^{-1} mod m.
 * Requires gcd(a, m) = 1 and 0 < a, 1 < m.
 */
LIBXS_API unsigned int libxs_mod_inverse_u32(unsigned int a, unsigned int m);
LIBXS_API size_t libxs_mod_inverse(size_t a, size_t m);

/**
 * Barrett reciprocal for a 32-bit modulus: floor(2^32 / p).
 * Used by libxs_mod_u32 and libxs_mod_u64 for fast reduction.
 */
LIBXS_API unsigned int libxs_barrett_rcp(unsigned int p);
/**
 * Radix-split power table entry: (1 << 18) mod p.
 * Used by libxs_mod_u64 for 64-bit reduction via radix-2^18 split.
 */
LIBXS_API unsigned int libxs_barrett_pow18(unsigned int p);
/**
 * Radix-split power table entry: (1 << 36) mod p.
 * Used by libxs_mod_u64 for 64-bit reduction via radix-2^18 split.
 */
LIBXS_API unsigned int libxs_barrett_pow36(unsigned int p);

/* error-free transformations: exact only as written, so no reassociation (see libxs_macros.h) */
LIBXS_PRAGMA_FASTMATH_OFF
/**
 * Error-free transformation of a sum (Knuth's TwoSum). Returns x = fl(a+b)
 * and, via err, the exact rounding error such that a + b == x + *err for
 * all a, b (also under underflow). Branch-free, six flops.
 */
LIBXS_API_INLINE double libxs_two_sum(double a, double b, double* err) {
  const double x = a + b;
  const double z = x - a;
  *err = (a - (x - z)) + (b - z);
  return x;
}

/**
 * Error-free transformation of a sum (Dekker's FastTwoSum). Returns
 * x = fl(a+b) and, via err, the rounding error such that a + b == x + *err.
 * Exact only when |a| >= |b| (three flops); use libxs_two_sum otherwise.
 */
LIBXS_API_INLINE double libxs_fast_two_sum(double a, double b, double* err) {
  const double x = a + b;
  *err = (a - x) + b;
  return x;
}

/**
 * Error-free transformation of a product (Dekker/Veltkamp TwoProduct).
 * Returns x = fl(a*b) and, via err, the rounding error such that
 * a * b == x + *err (exact when no underflow occurs). Uses the fused multiply
 * when LIBXS_FMA_ENABLED (two flops), otherwise Dekker's split (17 flops).
 * The builtin avoids relying on a C99 math.h declaration under strict C89.
 */
LIBXS_API_INLINE double libxs_two_product(double a, double b, double* err) {
  const double x = a * b;
#if defined(LIBXS_FMA_ENABLED)
  *err = LIBXS_FMA(a, b, -x);
#else
  const double factor = 134217729.0; /* 2^27 + 1 */
  const double ca = factor * a, cb = factor * b;
  const double a1 = ca - (ca - a), a2 = a - a1;
  const double b1 = cb - (cb - b), b2 = b - b1;
  *err = a2 * b2 - (((x - a1 * b1) - a2 * b1) - a1 * b2);
#endif
  return x;
}

LIBXS_PRAGMA_FASTMATH_ON


/** Round a single-precision value to BF16 (round-to-nearest-even). */
LIBXS_API_INLINE libxs_bf16_t libxs_round_bf16_f32(float x) {
#if defined(LIBXS_BF16)
  union { __bf16 h; uint16_t u; } cvt;
  cvt.h = (__bf16)x;
  return cvt.u;
#else
  union { float f; uint32_t u; } cvt;
  cvt.f = (float)x;
  cvt.u = (cvt.u + 0x7FFFU + ((cvt.u >> 16) & 1U)) & 0xFFFF0000U;
  return (libxs_bf16_t)(cvt.u >> 16);
#endif
}

/** Expand a BF16 encoding to single precision (exact). */
LIBXS_API_INLINE float libxs_bf16_to_f32(libxs_bf16_t v) {
#if defined(LIBXS_BF16)
  union { uint16_t u; __bf16 h; } cvt;
  cvt.u = v;
  return (float)cvt.h;
#else
  union { uint32_t u; float f; } cvt;
  cvt.u = (uint32_t)v << 16;
  return cvt.f;
#endif
}

/**
 * Round a double-precision value to BF16 (round-to-nearest-even).
 * When LIBXS_BF16 is defined, the compiler's native __bf16 cast is used;
 * otherwise a portable uint32 bit-manipulation path is taken.
 */
LIBXS_API_INLINE libxs_bf16_t libxs_round_bf16(double x) {
#if defined(LIBXS_BF16)
  union { __bf16 h; uint16_t u; } cvt;
  cvt.h = (__bf16)x;
  return cvt.u;
#else
  return libxs_round_bf16_f32((float)x);
#endif
}

/** Expand a BF16 encoding to double (exact). */
LIBXS_API_INLINE double libxs_bf16_to_f64(libxs_bf16_t v) {
#if defined(LIBXS_BF16)
  union { uint16_t u; __bf16 h; } cvt;
  cvt.u = v;
  return (double)cvt.h;
#else
  return (double)libxs_bf16_to_f32(v);
#endif
}

/**
 * Convert an 8-bit unsigned integer to BF16 (exact). BF16 carries eight
 * significand bits and hence every integer through 256, so the rounding in
 * libxs_round_bf16_f32 never fires for a u8 input.
 */
LIBXS_API_INLINE libxs_bf16_t libxs_u8_to_bf16(unsigned int v) {
  return libxs_round_bf16_f32((float)v);
}


/** Round a single-precision value to IEEE FP16 (round-to-nearest-even). */
LIBXS_API_INLINE libxs_f16_t libxs_round_f16_f32(float x) {
#if defined(LIBXS_F16)
  libxs_f16_t out;
  LIBXS_PRAGMA_LOSSY
  LIBXS_UNION_ASSIGN(libxs_f16_t, out, _Float16, (LIBXS_EXTENSION (_Float16)x));
  LIBXS_PRAGMA_LOSSY_END
  return out;
#else
  uint32_t bits, sign, exp32, mant32;
  uint32_t result;
  LIBXS_UNION_ASSIGN(uint32_t, bits, float, x);
  sign = (bits >> 16) & 0x8000U;
  exp32 = (bits >> 23) & 0xFFU;
  mant32 = bits & 0x7FFFFFU;
  if (0xFFU == exp32) {
    result = sign | 0x7C00U | (0 != mant32 ? 0x200U : 0U);
  }
  else {
    const int exp16 = (int)exp32 - 127 + 15;
    if (exp16 >= 0x1F) {
      result = sign | 0x7C00U;
    }
    else if (exp16 <= 0) {
      if (exp16 < -10) {
        result = sign;
      }
      else {
        uint32_t mant = mant32 | 0x800000U;
        const int shift = 14 - exp16;
        const uint32_t halfbit = (uint32_t)1 << (shift - 1);
        const uint32_t lower = mant & (((uint32_t)1 << shift) - 1);
        uint32_t rounded = mant >> shift;
        if (lower > halfbit || (lower == halfbit && (rounded & 1U))) {
          ++rounded;
        }
        result = sign | rounded;
      }
    }
    else {
      const uint32_t halfbit = 0x1000U;
      const uint32_t lower = mant32 & 0x1FFFU;
      uint32_t rounded = mant32 >> 13;
      result = sign | ((uint32_t)exp16 << 10) | rounded;
      if (lower > halfbit || (lower == halfbit && (rounded & 1U))) {
        ++result;
      }
    }
  }
  return (libxs_f16_t)result;
#endif
}


/** Expand an IEEE FP16 encoding to single precision (exact). */
LIBXS_API_INLINE float libxs_f16_to_f32(libxs_f16_t v) {
#if defined(LIBXS_F16)
  LIBXS_EXTENSION _Float16 h;
  float out;
  LIBXS_UNION_ASSIGN(_Float16, h, libxs_f16_t, v);
  out = (float)h;
  return out;
#else
  const uint32_t sign = ((uint32_t)v & 0x8000U) << 16;
  const uint32_t exp16 = ((uint32_t)v >> 10) & 0x1FU;
  const uint32_t mant16 = (uint32_t)v & 0x3FFU;
  uint32_t bits;
  float out;
  if (0 == exp16) {
    /**
     * Zero or subnormal, whose value is mant16 * 2^-24 exactly, so the multiply
     * normalizes it. Loop-free on purpose: a normalization loop here prevents a
     * caller's SIMD loop from vectorizing, which is the whole point of FP16
     * storage.
     */
    LIBXS_UNION_ASSIGN(uint32_t, bits, float,
      (float)mant16 * 5.9604644775390625e-08f);
    bits |= sign;
  }
  else if (0x1FU == exp16) {
    bits = sign | 0x7F800000U | (mant16 << 13);
  }
  else {
    bits = sign | ((exp16 - 15 + 127) << 23) | (mant16 << 13);
  }
  LIBXS_UNION_ASSIGN(float, out, uint32_t, bits);
  return out;
#endif
}

/** Round a double-precision value to IEEE FP16 (round-to-nearest-even). */
LIBXS_API_INLINE libxs_f16_t libxs_round_f16(double x) {
#if defined(LIBXS_F16)
  libxs_f16_t out;
  LIBXS_PRAGMA_LOSSY
  LIBXS_UNION_ASSIGN(libxs_f16_t, out, _Float16, (LIBXS_EXTENSION (_Float16)x));
  LIBXS_PRAGMA_LOSSY_END
  return out;
#else
  return libxs_round_f16_f32((float)x);
#endif
}

/** Expand an IEEE FP16 encoding to double (exact). */
LIBXS_API_INLINE double libxs_f16_to_f64(libxs_f16_t v) {
#if defined(LIBXS_F16)
  LIBXS_EXTENSION _Float16 h;
  LIBXS_UNION_ASSIGN(_Float16, h, libxs_f16_t, v);
  return (double)h;
#else
  return (double)libxs_f16_to_f32(v);
#endif
}

/**
 * Block conversions between a 16-bit storage format and FP32.
 *
 * A caller whose compute loop mixes the two widths does not vectorize: one
 * vector length has to serve both, and a strided 16-bit access is taken for a
 * gather. Converting a contiguous run into scratch first splits the loop into
 * one that widens and one that computes, and both then vectorize.
 */
LIBXS_API_INLINE void libxs_bf16_to_f32_block(float* dst,
  const libxs_bf16_t* src, size_t n)
{
  size_t i;
  LIBXS_PRAGMA_SIMD
  for (i = 0; i < n; ++i) dst[i] = libxs_bf16_to_f32(src[i]);
}

LIBXS_API_INLINE void libxs_round_bf16_f32_block(libxs_bf16_t* dst,
  const float* src, size_t n)
{
  size_t i;
  LIBXS_PRAGMA_SIMD
  for (i = 0; i < n; ++i) dst[i] = libxs_round_bf16_f32(src[i]);
}

LIBXS_API_INLINE void libxs_f16_to_f32_block(float* dst,
  const libxs_f16_t* src, size_t n)
{
  size_t i;
  LIBXS_PRAGMA_SIMD
  for (i = 0; i < n; ++i) dst[i] = libxs_f16_to_f32(src[i]);
}

LIBXS_API_INLINE void libxs_round_f16_f32_block(libxs_f16_t* dst,
  const float* src, size_t n)
{
  size_t i;
  LIBXS_PRAGMA_SIMD
  for (i = 0; i < n; ++i) dst[i] = libxs_round_f16_f32(src[i]);
}

/** Block conversion of 8-bit unsigned integers to BF16 (exact). */
LIBXS_API_INLINE void libxs_u8_to_bf16_block(libxs_bf16_t* dst,
  const unsigned char* src, size_t n)
{
  size_t i;
  LIBXS_PRAGMA_SIMD
  for (i = 0; i < n; ++i) dst[i] = libxs_u8_to_bf16(src[i]);
}

/**
 * Dekker split: decompose a value into ndigits BF16 residuals.
 * dst[0] holds the dominant digit, dst[ndigits-1] the finest.
 */
LIBXS_API_INLINE void libxs_dekker_bf16(double val, int ndigits,
  libxs_bf16_t* dst)
{
  double residual = val;
  int s;
  for (s = 0; s < ndigits; ++s) {
    const libxs_bf16_t bf = libxs_round_bf16(residual);
    dst[s] = bf;
    residual -= libxs_bf16_to_f64(bf);
  }
}

/** Float variant of libxs_dekker_bf16. */
LIBXS_API_INLINE void libxs_dekker_bf16_f32(float val, int ndigits,
  libxs_bf16_t* dst)
{
  float residual = val;
  int s;
  for (s = 0; s < ndigits; ++s) {
    libxs_bf16_t bf;
    bf = libxs_round_bf16_f32(residual);
    dst[s] = bf;
    residual -= libxs_bf16_to_f32(bf);
  }
}

/**
 * Fast 32-bit modular reduction via Barrett's method.
 * Returns x mod p using a precomputed reciprocal rcp = floor(2^32/p).
 * Valid for x < 2^32.
 */
LIBXS_API_INLINE unsigned int libxs_mod_u32(uint32_t x, unsigned int p,
  unsigned int rcp)
{
  const uint32_t q = (uint32_t)(((uint64_t)x * rcp) >> 32);
  uint32_t r = x - q * (uint32_t)p;
  if (r >= (uint32_t)p) r -= (uint32_t)p;
  return (unsigned int)r;
}

/**
 * Fast 64-bit modular reduction via radix-2^18 split and Barrett.
 * Decomposes x into three 18-bit chunks and recombines mod p:
 *   (a2*pow36 + a1*pow18 + a0) mod p
 * using the 32-bit Barrett libxs_mod_u32.
 * Valid for x < 2^54 and p < 8192 (ensures intermediate sum < 2^32).
 */
LIBXS_API_INLINE unsigned int libxs_mod_u64(uint64_t x, unsigned int p,
  unsigned int rcp, unsigned int pow18, unsigned int pow36)
{
  const uint32_t a0 = (uint32_t)(x & 0x3FFFFU);
  const uint32_t a1 = (uint32_t)((x >> 18) & 0x3FFFFU);
  const uint32_t a2 = (uint32_t)(x >> 36);
  return libxs_mod_u32(a2 * pow36 + a1 * pow18 + a0, p, rcp);
}

/* header-only: include implementation (deferred from libxs_macros.h) */
#if defined(LIBXS_SOURCE) && !defined(LIBXS_SOURCE_H) \
 && !defined(LIBXS_RNG_H) && !defined(LIBXS_PREDICT_H)
# include "libxs_source.h"
#endif

#endif /*LIBXS_MATH_H*/
