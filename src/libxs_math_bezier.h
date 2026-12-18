/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/

/* Sum of C(m, i) t^i (1 - t)^(m - i) q_i (Horner), q_i = ctrl_i, or n (ctrl_(i+1) - ctrl_i) with delta */
LIBXS_API_INLINE void internal_libxs_bezier_horner(double out[], const double ctrl[], int n, int dim,
  double t, int delta)
{
  const int reverse = (0.5 < t ? 1 : 0), m = (0 != delta ? n - 1 : n);
  const double s = (0 == reverse ? t / (1 - t) : (1 - t) / t), w = (0 == reverse ? 1 - t : t);
  double scale = 1;
  int c, i;
  for (i = 0; i < m; ++i) scale *= w;
  for (c = 0; c < dim; ++c) {
    double acc = 0, binom = 1;
    for (i = 0; i <= m; ++i) { /* index k runs from the far end towards the near end */
      const int k = (0 == reverse ? m - i : i);
      const double q = (0 != delta ? n * (ctrl[(k + 1) * dim + c] - ctrl[k * dim + c]) : ctrl[k * dim + c]);
      if (0 < i) binom = binom * (m - i + 1) / i;
      acc = acc * s + binom * q;
    }
    out[c] = acc * scale;
  }
}


/* Endpoint values exactly, which Horner in t / (1 - t) cannot reach at t = 1. */
LIBXS_API_INLINE void internal_libxs_bezier_value(double out[], const double ctrl[], int n, int dim,
  double t, int delta)
{
  if (0 == t || 1 == t) {
    const int k = (0 == t ? 0 : (0 != delta ? n - 1 : n));
    int c;
    for (c = 0; c < dim; ++c) {
      out[c] = (0 != delta ? n * (ctrl[(k + 1) * dim + c] - ctrl[k * dim + c]) : ctrl[k * dim + c]);
    }
  }
  else internal_libxs_bezier_horner(out, ctrl, n, dim, t, delta);
}


LIBXS_API int libxs_bezier_eval(double value[], double deriv[],
  const double ctrl[], int degree, int dim, double t)
{
  int result = EXIT_SUCCESS;
  if (NULL != ctrl && 0 <= degree && 0 < dim && (NULL != value || NULL != deriv)) {
    if (NULL != value) internal_libxs_bezier_value(value, ctrl, degree, dim, t, 0);
    if (NULL != deriv) {
      if (0 < degree) internal_libxs_bezier_value(deriv, ctrl, degree, dim, t, 1);
      else memset(deriv, 0, sizeof(double) * dim);
    }
  }
  else result = EXIT_FAILURE;
  return result;
}


/* Keeps the piece before t in place: point i becomes the first point of level i. */
LIBXS_API_INLINE void internal_libxs_bezier_left(double w[], int n, int dim, double t)
{
  int k, i, c;
  for (k = 1; k <= n; ++k) {
    for (i = n; i >= k; --i) {
      for (c = 0; c < dim; ++c) w[i * dim + c] = (1 - t) * w[(i - 1) * dim + c] + t * w[i * dim + c];
    }
  }
}


/* Keeps the piece after t in place; with left, it also collects the piece before t. */
LIBXS_API_INLINE void internal_libxs_bezier_right(double w[], double left[], int n, int dim, double t)
{
  int k, i, c;
  if (NULL != left) memcpy(left, w, sizeof(double) * dim);
  for (k = 1; k <= n; ++k) {
    for (i = 0; i <= n - k; ++i) {
      for (c = 0; c < dim; ++c) w[i * dim + c] = (1 - t) * w[i * dim + c] + t * w[(i + 1) * dim + c];
    }
    if (NULL != left) memcpy(left + k * dim, w, sizeof(double) * dim);
  }
}


LIBXS_API int libxs_bezier_split(double left[], double right[],
  const double ctrl[], int degree, int dim, double t)
{
  const size_t size = sizeof(double) * (degree + 1) * dim;
  int result = EXIT_SUCCESS;
  if (NULL != ctrl && 0 <= degree && 0 < dim && (NULL != left || NULL != right) && left != right) {
    if (NULL != right) {
      if (right != ctrl) memmove(right, ctrl, size);
      internal_libxs_bezier_right(right, left, degree, dim, t);
    }
    else {
      if (left != ctrl) memmove(left, ctrl, size);
      internal_libxs_bezier_left(left, degree, dim, t);
    }
  }
  else result = EXIT_FAILURE;
  return result;
}


LIBXS_API int libxs_bezier_segment(double out[],
  const double ctrl[], int degree, int dim, double t0, double t1)
{
  int result = EXIT_SUCCESS;
  if (NULL != out && NULL != ctrl && 0 <= degree && 0 < dim) {
    if (out != ctrl) memmove(out, ctrl, sizeof(double) * (degree + 1) * dim);
    if (1 != t1) internal_libxs_bezier_left(out, degree, dim, t1);
    if (0 != t0) internal_libxs_bezier_right(out, NULL, degree, dim, 0 != t1 ? t0 / t1 : 0);
  }
  else result = EXIT_FAILURE;
  return result;
}


LIBXS_API int libxs_bezier_elevate(double out[],
  const double ctrl[], int degree, int dim)
{
  int result = EXIT_SUCCESS, i, c;
  if (NULL != out && NULL != ctrl && 0 <= degree && 0 < dim) {
    const double n1 = degree + 1;
    if (out != ctrl) memmove(out, ctrl, sizeof(double) * (degree + 1) * dim);
    for (c = 0; c < dim; ++c) out[(degree + 1) * dim + c] = out[degree * dim + c];
    for (i = degree; 0 < i; --i) { /* downwards: point i - 1 and i are still the input's */
      const double a = i / n1;
      for (c = 0; c < dim; ++c) out[i * dim + c] = a * out[(i - 1) * dim + c] + (1 - a) * out[i * dim + c];
    }
  }
  else result = EXIT_FAILURE;
  return result;
}


/* Root at t (absolute tolerance tol) of a polynomial whose Bernstein coefficients w over [0, 1] change sign once. */
LIBXS_API_INLINE double internal_libxs_bezier_root(double work[], const double w[], int degree, double tol)
{
  double x0 = 0, x1 = 1, f0 = 0, f1 = 0, x = 0.5, fx = -1;
  int side = 0, i, it, k;
  for (i = 0; i <= degree && 0 == f0; ++i) f0 = w[i]; /* a zero end (a root found before): sign of the side */
  for (i = degree; 0 <= i && 0 == f1; --i) f1 = w[i];
  for (it = 0; it < 128 && tol < x1 - x0; ++it) { /* Illinois (regula falsi) */
    const double xs = x1 - f1 * (x1 - x0) / (f1 - f0);
    const double xm = ((x0 < xs && xs < x1) ? xs : (0.5 * (x0 + x1)));
    double fm;
    if (x0 < xm && xm < x1) { /* de Casteljau at xm */
      memcpy(work, w, sizeof(double) * (degree + 1));
      for (k = 1; k <= degree; ++k) for (i = 0; i <= degree - k; ++i) work[i] += xm * (work[i + 1] - work[i]);
      fm = work[0];
      if (0 > fx || fabs(fm) < fx) { /* the point of least value: a step onto the root leaves bisection the rest */
        x = xm;
        fx = fabs(fm);
      }
      if (0 < fm * f0) {
        x0 = xm;
        f0 = fm;
        if (1 == side) f1 *= 0.5;
        side = 1;
      }
      else if (0 != fm) {
        x1 = xm;
        f1 = fm;
        if (-1 == side) f0 *= 0.5;
        side = -1;
      }
      else x0 = x1 = xm; /* exact root */
    }
    else x0 = x1; /* no point in between: done */
  }
  return x;
}


LIBXS_API int libxs_bezier_roots(double roots[], int* nroots,
  const double coef[], int degree, double tol)
{
  int result = ((NULL != nroots && NULL != coef && 0 <= degree && (NULL == roots || 0 <= *nroots))
    ? EXIT_SUCCESS : EXIT_FAILURE);
  const int capacity = ((EXIT_SUCCESS == result && NULL != roots) ? *nroots : 0);
  const double eps = LIBXS_MAX(tol, DBL_EPSILON);
  double stack[4 * (2 * 64 + 1)], *w = NULL, last = -1; /* intervals (a, b, f(a), f(b)) to visit, or a root (t, t) */
  int top = 0, n = 0, pool = 0, i;
  if (EXIT_SUCCESS == result) {
    for (i = 0; i <= degree && 0 == coef[i]; ++i);
    if (degree < i) result = EXIT_FAILURE; /* zero polynomial */
  }
  if (EXIT_SUCCESS == result) {
    w = (double*)LIBXS_MATH_MALLOC(sizeof(double) * 2 * (degree + 1), pool);
    if (NULL == w) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) { /* depth-first, the lower half first: roots in increasing order */
    if (0 == coef[degree]) { stack[0] = stack[1] = 1; top = 1; } /* a root at 1: last */
    stack[4 * top] = 0; stack[4 * top + 1] = 1; stack[4 * top + 2] = coef[0]; stack[4 * top + 3] = coef[degree]; ++top;
    if (0 == coef[0]) { stack[4 * top] = stack[4 * top + 1] = 0; ++top; } /* a root at 0: first */
  }
  while (0 < top && EXIT_SUCCESS == result) {
    const double a = stack[4 * top - 4], b = stack[4 * top - 3];
    double t = -1;
    --top;
    if (a < b) {
      const double m = 0.5 * (a + b);
      int var = 0, s = 0;
      libxs_bezier_segment(w, coef, degree, 1, a, b);
      w[0] = stack[4 * top + 2]; /* ends as both neighbors saw them: rounding cannot hide a sign change */
      w[degree] = stack[4 * top + 3];
      for (i = 0; i <= degree; ++i) { /* sign changes of the coefficients (Descartes) */
        const int si = (0 < w[i] ? 1 : (0 > w[i] ? -1 : 0));
        if (0 != si) {
          if (0 != s && si != s) ++var;
          s = si;
        }
      }
      if (1 == var) t = a + (b - a) * internal_libxs_bezier_root(w + degree + 1, w, degree, eps / (b - a));
      else if (1 < var) {
        if (b - a <= eps || m <= a || b <= m) t = m; /* roots closer than the tolerance: one */
        else { /* the upper half, the root between (if any), then the lower half */
          const double fa = w[0], fb = w[degree];
          libxs_bezier_eval(&t, NULL, w, degree, 1, 0.5); /* f(m) once, for both halves */
          stack[4 * top] = m; stack[4 * top + 1] = b; stack[4 * top + 2] = t; stack[4 * top + 3] = fb; ++top;
          if (0 == t) { stack[4 * top] = stack[4 * top + 1] = m; ++top; }
          stack[4 * top] = a; stack[4 * top + 1] = m; stack[4 * top + 2] = fa; stack[4 * top + 3] = t; ++top;
          t = -1;
        }
      }
    }
    else t = a; /* a root at the end of an interval */
    if (0 <= t && (0 > last || eps < t - last)) { /* a root (rounding may give both halves the same) */
      last = t;
      if (n < capacity) roots[n] = t;
      ++n;
    }
  }
  if (NULL != roots && capacity < n) result = EXIT_FAILURE; /* all counted, the first ones kept */
  LIBXS_MATH_FREE(w, pool);
  if (NULL != nroots) *nroots = n;
  return result;
}


/* Direction of a control point from the point (rational: projected), or 0 if w <= 0. */
LIBXS_API_INLINE int internal_libxs_bezier_dir(double d[2], const double w[], int dim, const double point[])
{
  int result = 1;
  if (3 == dim) {
    if (0 < w[2]) { d[0] = w[0] / w[2] - point[0]; d[1] = w[1] / w[2] - point[1]; }
    else { d[0] = d[1] = 0; result = 0; }
  }
  else { d[0] = w[0] - point[0]; d[1] = w[1] - point[1]; }
  return result;
}


LIBXS_API int libxs_bezier_angle(double* angle,
  const double ctrl[], int degree, int dim, const double point[])
{
  const int size = (degree + 1) * dim, maxdepth = 64;
  int result = ((NULL != angle && NULL != ctrl && NULL != point && 0 <= degree && (2 == dim || 3 == dim))
    ? EXIT_SUCCESS : EXIT_FAILURE);
  int depth[64 + 2], top = 0, pool = 0, i;
  double *stack = NULL, sum = 0, tol = 0;
  if (EXIT_SUCCESS == result) { /* tolerance: rounding relative to the extent of the curve and the point */
    double scale = LIBXS_MAX(fabs(point[0]), fabs(point[1])), d[2];
    for (i = 0; i <= degree && EXIT_SUCCESS == result; ++i) {
      if (0 != internal_libxs_bezier_dir(d, ctrl + i * dim, dim, point)) {
        scale = LIBXS_MAX(scale, LIBXS_MAX(fabs(d[0] + point[0]), fabs(d[1] + point[1])));
      }
      else result = EXIT_FAILURE; /* a weight not positive */
    }
    tol = 64 * DBL_EPSILON * scale;
  }
  if (EXIT_SUCCESS == result) { /* depth-first: a split keeps its later piece below the earlier one */
    stack = (double*)LIBXS_MATH_MALLOC(sizeof(double) * size * (maxdepth + 2), pool);
    if (NULL != stack) {
      memcpy(stack, ctrl, sizeof(double) * size);
      depth[0] = 0;
      top = 1;
    }
    else result = EXIT_FAILURE;
  }
  while (0 < top && EXIT_SUCCESS == result) {
    double* const w = stack + (size_t)(top - 1) * size;
    double d0[2], dn[2], d[2], lo = 0, hi = 0, dmax = 0;
    int hull = 1; /* the point is outside of the control points' hull */
    for (i = 0; i <= degree && EXIT_SUCCESS == result; ++i) { /* distance of the control points to the point */
      if (0 != internal_libxs_bezier_dir(d, w + i * dim, dim, point)) dmax = LIBXS_MAX(dmax, LIBXS_MAX(fabs(d[0]), fabs(d[1])));
      else result = EXIT_FAILURE; /* a weight not positive */
    }
    if (EXIT_SUCCESS == result) {
      internal_libxs_bezier_dir(d0, w, dim, point);
      internal_libxs_bezier_dir(dn, w + degree * dim, dim, point);
      if (dmax <= tol || (fabs(d0[0]) <= tol && fabs(d0[1]) <= tol) || (fabs(dn[0]) <= tol && fabs(dn[1]) <= tol)) {
        result = EXIT_FAILURE; /* the curve passes through the point (within rounding) */
      }
    }
    for (i = 1; i <= degree && 0 != hull && EXIT_SUCCESS == result; ++i) { /* angles relative to the first point, within less than pi */
      internal_libxs_bezier_dir(d, w + i * dim, dim, point);
      if (0 != d[0] || 0 != d[1]) {
        const double a = atan2(d0[0] * d[1] - d0[1] * d[0], d0[0] * d[0] + d0[1] * d[1]);
        if (a < lo) lo = a;
        if (a > hi) hi = a;
        if (M_PI <= hi - lo) hull = 0;
      }
      else hull = 0;
    }
    if (EXIT_SUCCESS == result) {
      if (0 != hull) { /* the piece cannot go around the point: angle between its end points */
        sum += atan2(d0[0] * dn[1] - d0[1] * dn[0], d0[0] * dn[0] + d0[1] * dn[1]);
        --top;
      }
      else if (depth[top - 1] < maxdepth) { /* halves: the later one stays, the earlier one goes on top */
        internal_libxs_bezier_right(w, w + size, degree, dim, 0.5);
        depth[top] = ++depth[top - 1];
        ++top;
      }
      else result = EXIT_FAILURE; /* the curve passes through the point (numerically) */
    }
  }
  LIBXS_MATH_FREE(stack, pool);
  if (EXIT_SUCCESS == result) *angle = sum;
  return result;
}


LIBXS_API int libxs_bspline_bezier(double out[], int* nseg,
  const double knots[], int nknots, const double ctrl[], int ncontrol, int dim, double tol)
{
  const int p = nknots - ncontrol - 1;
  int result = ((NULL != nseg && NULL != ctrl && 0 < p && 0 < dim) ? EXIT_SUCCESS : EXIT_FAILURE);
  int i, k, s, n = 0, j, c, pool = 0;
  double *u = NULL, *w = NULL;
  if (EXIT_SUCCESS == result) { /* merged copy of the knots and room for the points, both with room for the insertions */
    const size_t room = (size_t)nknots * (p + 1);
    u = (double*)LIBXS_MATH_MALLOC(sizeof(double) * room * (1 + (NULL != out ? dim : 0)), pool);
    if (NULL != u && NULL != out) w = u + room;
    if (NULL != u && NULL == knots) { /* clamped uniform knots */
      const int m = nknots - 2 * p - 1;
      for (i = 0; i < nknots; ++i) u[i] = (double)(i <= p ? 0 : (i - p < m ? i - p : m));
    }
    else if (NULL != u && knots[0] < knots[nknots - 1]) {
      const double eps = (0 < tol ? tol : 0) * (knots[nknots - 1] - knots[0]);
      u[0] = knots[0];
      for (i = 1; i < nknots; ++i) u[i] = (knots[i] - u[i - 1] <= eps ? u[i - 1] : knots[i]);
    }
    else if (NULL != u) u[0] = u[nknots - 1] = 0; /* fails below */
    if (NULL != u && u[0] < u[nknots - 1] && u[p] < u[nknots - 1 - p]) { /* domain [u_p, u_ncontrol] */
      const double a = u[p], b = u[nknots - 1 - p];
      for (i = 1, n = 1; i < nknots && EXIT_SUCCESS == result; ++i) {
        if (u[i] < u[i - 1]) result = EXIT_FAILURE; /* not ascending */
        else if (a < u[i] && u[i] < b && u[i] != u[i - 1]) ++n; /* distinct knot inside the domain */
      }
      for (i = 0; i < nknots && EXIT_SUCCESS == result; i += s) { /* inside: discontinuous beyond multiplicity p */
        for (s = 1; i + s < nknots && u[i + s] == u[i];) ++s;
        if ((a < u[i] && u[i] < b) ? (p < s) : (p + 1 < s)) result = EXIT_FAILURE;
      }
      *nseg = n;
    }
    else result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result && NULL != w) {
    const double a = u[p], b = u[nknots - 1 - p];
    int npoints = ncontrol, size = nknots, first = p;
    memcpy(w, ctrl, sizeof(double) * ncontrol * dim);
    while (0 < first && u[first - 1] == a) --first; /* first index of a */
    for (i = first; i < size && u[i] <= b;) { /* insert each knot of [a, b] up to multiplicity p (Boehm) */
      const double t = u[i];
      for (s = 0; i + s < size && t == u[i + s];) ++s;
      if (s < p) {
        k = i + s - 1; /* last index of t */
        for (j = npoints; j > k - p; --j) { /* downwards: points j - 1 and j are still the old ones */
          double* const q = w + (size_t)j * dim;
          if (j > k - s) memcpy(q, q - dim, sizeof(double) * dim);
          else {
            const double alpha = (t - u[j]) / (u[j + p] - u[j]);
            for (c = 0; c < dim; ++c) q[c] = alpha * q[c] + (1 - alpha) * q[c - dim];
          }
        }
        memmove(u + k + 2, u + k + 1, sizeof(double) * (size - k - 1));
        u[k + 1] = t;
        ++npoints;
        ++size;
      }
      else i += s;
    }
    for (k = first; k + 1 < size && u[k + 1] == a;) ++k; /* last index of a: point k - p is the curve at a */
    if (p <= k && k - p + p * n + 1 <= npoints) {
      memcpy(out, w + (size_t)(k - p) * dim, sizeof(double) * (p * n + 1) * dim);
    }
    else result = EXIT_FAILURE;
  }
  LIBXS_MATH_FREE(u, pool);
  return result;
}
