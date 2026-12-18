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


/* Winding number of closed pieces (ncurve quadratics, dim components) around a point, or -99 on failure. */
static int winding(const double ctrl[], int ncurve, int dim, double x, double y)
{
  const double point[] = { x, y };
  double sum = 0, angle = 0;
  int result = 0, i;
  for (i = 0; i < ncurve && -99 != result; ++i) {
    if (EXIT_SUCCESS == libxs_bezier_angle(&angle, ctrl + i * 3 * dim, 2, dim, point)) sum += angle;
    else result = -99;
  }
  if (-99 != result) {
    const double turns = sum / (2 * M_PI);
    result = (int)floor(turns + 0.5);
    if (1E-9 < fabs(turns - result)) result = -98; /* not a whole number of turns */
  }
  return result;
}


/* Bernstein coefficients (degree nroots) of the product of (t - roots[k]). */
static void bernstein_from_roots(double coef[], const double roots[], int nroots)
{
  int n, j;
  coef[0] = 1;
  for (n = 0; n < nroots; ++n) { /* times (1 - t) (-r) + t (1 - r) */
    const double l0 = -roots[n], l1 = 1 - roots[n];
    coef[n + 1] = coef[n] * l1;
    for (j = n; 0 < j; --j) coef[j] = ((n + 1 - j) * coef[j] * l0 + j * coef[j - 1] * l1) / (n + 1);
    coef[0] *= l0;
  }
}


/* Roots of the product of (t - given[k]) against want (nwant of them, within tol); -1 if more than fit. */
static int check_roots(const char* name, const double given[], int ngiven, const double want[], int nwant, double tol)
{
  double coef[16], roots[8];
  int result = EXIT_SUCCESS, n = 8, i;
  bernstein_from_roots(coef, given, ngiven);
  result = libxs_bezier_roots(roots, &n, coef, ngiven, 1E-13);
  if (EXIT_SUCCESS == result && n != nwant) {
    fprintf(stderr, "roots (%s): %i roots, expected %i\n", name, n, nwant);
    result = EXIT_FAILURE;
  }
  for (i = 0; i < n && EXIT_SUCCESS == result; ++i) {
    if (tol < fabs(roots[i] - want[i])) {
      fprintf(stderr, "roots (%s): root %i at %.17g, expected %.17g\n", name, i, roots[i], want[i]);
      result = EXIT_FAILURE;
    }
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
  int result = EXIT_SUCCESS, i, c, k, nseg = 0;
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
  /* knots NULL: clamped uniform (9 points, cubic: 6 segments) */
  if (EXIT_SUCCESS == result) {
    static const double uniform[] = { 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 6, 6, 6 };
    double ubez[19 * DIM];
    result = libxs_bspline_bezier(ubez, &nseg, NULL, 13, bctrl, ncontrol, DIM, 0);
    if (EXIT_SUCCESS == result && 6 != nseg) {
      fprintf(stderr, "bspline: %i uniform segments, expected 6\n", nseg);
      result = EXIT_FAILURE;
    }
    for (i = 0; i < 6 * 8 && EXIT_SUCCESS == result; ++i) {
      const int s = i / 8;
      const double t = (i % 8) / 8.0;
      for (c = 0; c < DIM && EXIT_SUCCESS == result; ++c) {
        result = check("uniform", ref_bezier(ubez + s * 3 * DIM, 3, c, t), ref_bspline(uniform, 13, bctrl, 3, c, s + t));
      }
    }
  }
  /* unclamped knot vectors (uniform, and doubled end knots): the curve over [knots[3], knots[9]] */
  for (k = 0; k < 2 && EXIT_SUCCESS == result; ++k) {
    static const double open[][13] = {
      { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, { 0, 0, 0.5, 1, 2, 2.5, 3, 4, 5, 5.5, 6, 6, 6 }
    };
    double obez[19 * DIM];
    result = libxs_bspline_bezier(obez, &nseg, open[k], 13, bctrl, ncontrol, DIM, 0);
    if (EXIT_SUCCESS == result && 6 != nseg) {
      fprintf(stderr, "bspline: %i unclamped segments, expected 6\n", nseg);
      result = EXIT_FAILURE;
    }
    for (i = 0; i < 6 * 8 && EXIT_SUCCESS == result; ++i) {
      const int s = i / 8;
      const double t = (i % 8) / 8.0, x0 = open[k][3 + s], x1 = open[k][4 + s];
      for (c = 0; c < DIM && EXIT_SUCCESS == result; ++c) {
        result = check("unclamped", ref_bezier(obez + s * 3 * DIM, 3, c, t),
          ref_bspline(open[k], 13, bctrl, 3, c, x0 + (x1 - x0) * t));
      }
    }
  }
  /* an interior knot of more than degree multiplicity (discontinuous) is rejected, before out is written */
  if (EXIT_SUCCESS == result) {
    static const double jump[] = { 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2 };
    if (EXIT_SUCCESS == libxs_bspline_bezier(bez, &nseg, jump, 12, bctrl, 8, DIM, 0)) {
      fprintf(stderr, "bspline: a discontinuous knot vector accepted\n");
      result = EXIT_FAILURE;
    }
  }
  /* angle: a rational circle in four quarters, and the boundary of [-1, 1]^2 under z^2 (twice around 0) */
  if (EXIT_SUCCESS == result) {
    static const double sq[] = { -1, -1, 1, -1, 1, 1, -1, 1, -1, -1 };
    static const double pts[][3] = { /* x, y, expected winding of the circle (c) and of z^2 (z) */
      { 0, 0, 1 }, { 0.3, -0.2, 1 }, { 0.999999, 0, 1 }, { 2, 0, 0 }, { -0.7, 0.7, 1 }
    };
    const double h = sqrt(0.5);
    double circle[4 * 3 * 3], square[4 * 3 * 2], angle = 0, line[] = { 1, 0, 0, 1 }, origin[] = { 0, 0 };
    for (i = 0; i < 4; ++i) {
      const double a = i * M_PI / 2, ca = cos(a), sa = sin(a), cb = cos(a + M_PI / 2), sb = sin(a + M_PI / 2);
      double* const q = circle + i * 9;
      const double* const z0 = sq + 2 * i;
      const double* const z1 = sq + 2 * i + 2;
      q[0] = ca; q[1] = sa; q[2] = 1;
      q[3] = h * (ca - sa); q[4] = h * (sa + ca); q[5] = h;
      q[6] = cb; q[7] = sb; q[8] = 1;
      /* (z0 (1 - t) + z1 t)^2 has the control points z0^2, z0 z1, z1^2 */
      square[i * 6 + 0] = z0[0] * z0[0] - z0[1] * z0[1]; square[i * 6 + 1] = 2 * z0[0] * z0[1];
      square[i * 6 + 2] = z0[0] * z1[0] - z0[1] * z1[1]; square[i * 6 + 3] = z0[0] * z1[1] + z0[1] * z1[0];
      square[i * 6 + 4] = z1[0] * z1[0] - z1[1] * z1[1]; square[i * 6 + 5] = 2 * z1[0] * z1[1];
    }
    for (i = 0; i < (int)(sizeof(pts) / sizeof(*pts)) && EXIT_SUCCESS == result; ++i) {
      const int wc = winding(circle, 4, 3, pts[i][0], pts[i][1]);
      if (wc != (int)pts[i][2]) {
        fprintf(stderr, "angle (circle) at %g %g: winding %i, expected %i\n", pts[i][0], pts[i][1], wc, (int)pts[i][2]);
        result = EXIT_FAILURE;
      }
    }
    if (EXIT_SUCCESS == result && (2 != winding(square, 4, 2, 0, 0.01) || 2 != winding(square, 4, 2, 0.1, 0.05)
        || 0 != winding(square, 4, 2, 5, 0)))
    {
      fprintf(stderr, "angle: z^2 does not wind twice around its roots\n");
      result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) { /* open piece: a quarter turn */
      result = libxs_bezier_angle(&angle, line, 1, 2, origin);
      if (EXIT_SUCCESS == result) result = check("angle (line)", angle, M_PI / 2);
    }
    if (EXIT_SUCCESS == result && -99 != winding(circle, 4, 3, 0, 1)) { /* on the curve */
      fprintf(stderr, "angle: a point on the curve is accepted\n");
      result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) { /* a weight that is not positive */
      circle[5] = -h;
      if (-99 != winding(circle, 4, 3, 0, 0)) {
        fprintf(stderr, "angle: a negative weight is accepted\n");
        result = EXIT_FAILURE;
      }
    }
  }
  if (EXIT_SUCCESS == result) { /* roots: outside [0, 1] left out, at the ends and halving points, close, triple, Rump, Wilkinson */
    const double given[] = { 0.9, -0.2, 0.36, 1.5, 0.1, 0.35 }, want[] = { 0.1, 0.35, 0.36, 0.9 };
    const double ends[] = { 1, 0.25, 0, 0.5 }, endw[] = { 0, 0.25, 0.5, 1 };
    const double triple[] = { 0.7, 0.3, 0.3, 0.3 }, triplew[] = { 0.3, 0.7 }, lin[] = { 0.3 };
    double coef[8], roots[2];
    int nr = 2;
    result = check_roots("simple", given, 6, want, 4, 1E-12);
    if (EXIT_SUCCESS == result) result = check_roots("ends", ends, 4, endw, 4, 1E-12);
    if (EXIT_SUCCESS == result) result = check_roots("triple", triple, 4, triplew, 2, 1E-5);
    if (EXIT_SUCCESS == result) result = check_roots("linear", lin, 1, lin, 1, 1E-15);
    if (EXIT_SUCCESS == result) { /* more roots than fit: fails, and gives the number */
      bernstein_from_roots(coef, given, 6);
      if (EXIT_SUCCESS == libxs_bezier_roots(roots, &nr, coef, 6, 0) || 4 != nr) {
        fprintf(stderr, "roots: more than fit is accepted (%i)\n", nr);
        result = EXIT_FAILURE;
      }
      nr = 0;
      if (EXIT_SUCCESS == result && (EXIT_SUCCESS != libxs_bezier_roots(NULL, &nr, coef, 6, 0) || 4 != nr)) {
        fprintf(stderr, "roots: %i counted, expected 4\n", nr);
        result = EXIT_FAILURE;
      }
    }
    if (EXIT_SUCCESS == result) { /* zero polynomial */
      coef[0] = coef[1] = coef[2] = 0;
      nr = 2;
      if (EXIT_SUCCESS == libxs_bezier_roots(roots, &nr, coef, 2, 0)) {
        fprintf(stderr, "roots: the zero polynomial is accepted\n");
        result = EXIT_FAILURE;
      }
    }
    if (EXIT_SUCCESS == result) { /* Rump's polynomial (degree 9) of a root at a halving point: values cancel to noise */
      static const double rump_half[] = {
        -1.2664507829602483e+38, -9.8508105412827352e+37, -7.0367943919768448e+37, -4.2224593547064855e+37,
        -1.4078054024913097e+37, 1.4071674916510479e+37, 4.2224593547049715e+37, 7.038070213656864e+37,
        9.8540000954951468e+37, 1.2670249027210264e+38
      };
      static const double rump_38[] = {
        -9.4989190165118667e+37, -6.6849028554027386e+37, -3.8705678097007682e+37, -1.0559138524261151e+37,
        1.759059043403082e+37, 4.5743509047707022e+37, 7.3899617586626441e+37, 1.0205891632066824e+38,
        1.3022140551973182e+38, 1.5838708545373669e+38
      };
      static const double rump_narrow[] = {
        -1.2370483732179178e+35, -9.6214879556095419e+34, -6.872491874860398e+34, -4.1234954899317257e+34,
        -1.3744988008234974e+34, 1.3744981924643112e+34, 4.1234954899317257e+34, 6.8724930915787707e+34,
        9.6214909974054705e+34, 1.2370489207411852e+35
      };
      const double* const rump[] = { rump_half, rump_38, rump_narrow };
      const double rumpw[] = { 0.5, 0.375, 0.5 };
      int k;
      for (k = 0; k < 3 && EXIT_SUCCESS == result; ++k) {
        nr = 2;
        if (EXIT_SUCCESS != libxs_bezier_roots(roots, &nr, rump[k], 9, 1E-13) || 1 != nr || 1E-12 < fabs(roots[0] - rumpw[k])) {
          fprintf(stderr, "roots (Rump %i): %i roots, the first at %.17g, expected %.17g\n", k, nr, roots[0], rumpw[k]);
          result = EXIT_FAILURE;
        }
      }
    }
    if (EXIT_SUCCESS == result) { /* Wilkinson's polynomial of degree 20, roots k/21 */
      static const double wilk[] = { /* correctly rounded: a rounding of the builder moves roots by 1E-9 */
        8.7445753072965504e-09, -2.4289165329040658e-08, 5.7835723049815771e-08, -1.2069835416641299e-07,
        2.2396345167272908e-07, -3.7317943567254429e-07, 5.6229326967385456e-07, -7.699850397270919e-07,
        9.6161013746874175e-07, -1.0978024735498947e-06, 1.1471928790446529e-06, -1.0978024735498947e-06,
        9.6161013746874175e-07, -7.699850397270919e-07, 5.6229326967385456e-07, -3.7317943567254429e-07,
        2.2396345167272908e-07, -1.2069835416641299e-07, 5.7835723049815771e-08, -2.4289165329040658e-08,
        8.7445753072965504e-09
      };
      double wroot[20], wroots[24];
      int k;
      for (k = 0; k < 20; ++k) wroot[k] = (k + 1) / 21.0;
      nr = 24;
      if (EXIT_SUCCESS != libxs_bezier_roots(wroots, &nr, wilk, 20, 1E-13) || 20 != nr) {
        fprintf(stderr, "roots (Wilkinson): %i roots, expected 20\n", nr);
        result = EXIT_FAILURE;
      }
      for (k = 0; k < nr && EXIT_SUCCESS == result; ++k) {
        if (1E-9 < fabs(wroots[k] - wroot[k])) {
          fprintf(stderr, "roots (Wilkinson): root %i at %.17g, expected %.17g\n", k, wroots[k], wroot[k]);
          result = EXIT_FAILURE;
        }
      }
    }
  }
  if (EXIT_SUCCESS == result) fprintf(stdout, "OK\n");
  return result;
}
