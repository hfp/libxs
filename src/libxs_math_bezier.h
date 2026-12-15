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


LIBXS_API int libxs_bspline_bezier(double out[], int* nseg,
  const double knots[], int nknots, const double ctrl[], int ncontrol, int dim, double tol)
{
  const int p = nknots - ncontrol - 1;
  int result = ((NULL != nseg && NULL != knots && NULL != ctrl && 0 < p && 0 < dim) ? EXIT_SUCCESS : EXIT_FAILURE);
  int i, k, s, n = 0, j, c, pool = 0;
  double* u = NULL;
  if (EXIT_SUCCESS == result) { /* merged copy of the knots, with room for the insertions */
    const double eps = (0 < tol ? tol : 0) * (knots[nknots - 1] - knots[0]);
    u = (double*)LIBXS_MATH_MALLOC(sizeof(double) * (size_t)nknots * (p + 1), pool);
    if (NULL != u && knots[0] < knots[nknots - 1]) {
      u[0] = knots[0];
      for (i = 1; i < nknots; ++i) u[i] = (knots[i] - u[i - 1] <= eps ? u[i - 1] : knots[i]);
      for (i = 1; i <= p && EXIT_SUCCESS == result; ++i) { /* clamped */
        if (u[i] != u[0] || u[nknots - 1 - i] != u[nknots - 1]) result = EXIT_FAILURE;
      }
      for (i = 1, n = 1; i < nknots && EXIT_SUCCESS == result; ++i) {
        if (u[i] < u[i - 1]) result = EXIT_FAILURE; /* not ascending */
        else if (p < i && i < nknots - p - 1 && u[i] != u[i - 1]) ++n; /* distinct interior knot */
      }
      *nseg = n;
    }
    else result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result && NULL != out) {
    int npoints = ncontrol, size = nknots;
    memmove(out, ctrl, sizeof(double) * ncontrol * dim);
    for (i = p + 1; i < size - p - 1;) { /* insert each interior knot up to multiplicity p (Boehm) */
      const double t = u[i];
      for (s = 0; i + s < size && t == u[i + s];) ++s;
      if (s < p) {
        k = i + s - 1; /* last index of t */
        for (j = npoints; j > k - p; --j) { /* downwards: points j - 1 and j are still the old ones */
          double* const q = out + (size_t)j * dim;
          if (j > k - s) memcpy(q, q - dim, sizeof(double) * dim);
          else {
            const double a = (t - u[j]) / (u[j + p] - u[j]);
            for (c = 0; c < dim; ++c) q[c] = a * q[c] + (1 - a) * q[c - dim];
          }
        }
        memmove(u + k + 2, u + k + 1, sizeof(double) * (size - k - 1));
        u[k + 1] = t;
        ++npoints;
        ++size;
      }
      else i += s;
    }
    if (npoints != p * n + 1) result = EXIT_FAILURE;
  }
  LIBXS_MATH_FREE(u, pool);
  return result;
}
