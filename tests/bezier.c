/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxs/libxs_math.h>

#define DIM 2
#define TOL 1E-12


/* Reference: sum over i of C(n, i) t^i (1 - t)^(n - i) ctrl_i, component c. */
static double ref_bezier(const double ctrl[], int n, int c, double t)
{
  double result = 0, binom = 1;
  int i;
  for (i = 0; i <= n; ++i) {
    if (0 < i) binom = binom * (n - i + 1) / i;
    result += binom * pow(t, i) * pow(1 - t, n - i) * ctrl[i * DIM + c];
  }
  return result;
}


/* Reference: B-spline of degree p at t (de Boor), component c. */
static double ref_bspline(const double knots[], int nknots, const double ctrl[], int p, int c, double t)
{
  double d[16];
  int k = p, j, r;
  while (k < nknots - p - 2 && knots[k + 1] <= t) ++k;
  for (j = 0; j <= p; ++j) d[j] = ctrl[(j + k - p) * DIM + c];
  for (r = 1; r <= p; ++r) {
    for (j = p; j >= r; --j) {
      const double a = (t - knots[j + k - p]) / (knots[j + 1 + k - r] - knots[j + k - p]);
      d[j] = (1 - a) * d[j - 1] + a * d[j];
    }
  }
  return d[p];
}


static int check(const char what[], double got, double want)
{
  const int result = (fabs(got - want) <= TOL * LIBXS_MAX(1, fabs(want)) ? EXIT_SUCCESS : EXIT_FAILURE);
  if (EXIT_SUCCESS != result) fprintf(stderr, "%s: %.17g, expected %.17g\n", what, got, want);
  return result;
}


int main(void)
{
  static const double ctrl[] = { 0, 0, 1, 3, 3, 4, 5, -1, 6, 2 }; /* quartic */
  static const double ts[] = { 0, 0.125, 0.3, 0.5, 0.7, 0.875, 1, 1.25 };
  /* cubic B-spline: interior knots 1, 2 (double), 3, and a near-duplicate of 3 */
  static const double knots[] = { 0, 0, 0, 0, 1, 2, 2, 3, 3 + 1E-15, 4, 4, 4, 4 };
  static const double bctrl[] = { 0, 0, 1, 2, 2, -1, 3, 0, 4, 3, 5, 1, 6, 4, 7, 2, 8, 0 };
  const int n = 4, nknots = 13, ncontrol = 9;
  double left[5 * DIM], right[5 * DIM], seg[6 * DIM], value[DIM], deriv[DIM], bez[16 * DIM];
  int result = EXIT_SUCCESS, i, c, nseg = 0;
  for (i = 0; i < (int)(sizeof(ts) / sizeof(*ts)) && EXIT_SUCCESS == result; ++i) {
    const double t = ts[i], h = 1E-6;
    result = libxs_bezier_eval(value, deriv, ctrl, n, DIM, t);
    for (c = 0; c < DIM && EXIT_SUCCESS == result; ++c) {
      result = check("eval", value[c], ref_bezier(ctrl, n, c, t));
      if (EXIT_SUCCESS == result) { /* derivative against a central difference */
        const double fd = (ref_bezier(ctrl, n, c, t + h) - ref_bezier(ctrl, n, c, t - h)) / (2 * h);
        if (1E-6 * LIBXS_MAX(1, fabs(fd)) < fabs(deriv[c] - fd)) {
          fprintf(stderr, "deriv: %g, expected %g\n", deriv[c], fd);
          result = EXIT_FAILURE;
        }
      }
    }
  }
  /* split at 0.3: the pieces reproduce the curve */
  if (EXIT_SUCCESS == result) result = libxs_bezier_split(left, right, ctrl, n, DIM, 0.3);
  for (i = 0; i <= 8 && EXIT_SUCCESS == result; ++i) {
    const double s = i / 8.0;
    for (c = 0; c < DIM && EXIT_SUCCESS == result; ++c) {
      result = check("split (left)", ref_bezier(left, n, c, s), ref_bezier(ctrl, n, c, 0.3 * s));
      if (EXIT_SUCCESS == result) {
        result = check("split (right)", ref_bezier(right, n, c, s), ref_bezier(ctrl, n, c, 0.3 + 0.7 * s));
      }
    }
  }
  /* segment in place, then degree elevation in place */
  if (EXIT_SUCCESS == result) {
    memcpy(seg, ctrl, sizeof(ctrl));
    result = libxs_bezier_segment(seg, seg, n, DIM, 0.25, 0.625);
  }
  if (EXIT_SUCCESS == result) result = libxs_bezier_elevate(seg, seg, n, DIM);
  for (i = 0; i <= 8 && EXIT_SUCCESS == result; ++i) {
    const double s = i / 8.0;
    for (c = 0; c < DIM && EXIT_SUCCESS == result; ++c) {
      result = check("segment", ref_bezier(seg, n + 1, c, s), ref_bezier(ctrl, n, c, 0.25 + 0.375 * s));
    }
  }
  /* B-spline to Bezier: count first, then the segments against de Boor */
  if (EXIT_SUCCESS == result) result = libxs_bspline_bezier(NULL, &nseg, knots, nknots, bctrl, ncontrol, DIM, 1E-9);
  if (EXIT_SUCCESS == result && 4 != nseg) {
    fprintf(stderr, "bspline: %i segments, expected 4\n", nseg);
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) result = libxs_bspline_bezier(bez, &nseg, knots, nknots, bctrl, ncontrol, DIM, 1E-9);
  for (i = 0; i < 4 * 8 && EXIT_SUCCESS == result; ++i) {
    const int s = i / 8;
    const double t = (i % 8) / 8.0;
    for (c = 0; c < DIM && EXIT_SUCCESS == result; ++c) {
      result = check("bspline", ref_bezier(bez + s * 3 * DIM, 3, c, t), ref_bspline(knots, nknots, bctrl, 3, c, s + t));
    }
  }
  /* an unclamped knot vector is rejected */
  if (EXIT_SUCCESS == result) {
    static const double open[] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    if (EXIT_SUCCESS == libxs_bspline_bezier(NULL, &nseg, open, 8, bctrl, 4, DIM, 0)) {
      fprintf(stderr, "bspline: unclamped knots accepted\n");
      result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS == result) fprintf(stdout, "OK\n");
  return result;
}
