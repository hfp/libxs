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
 * Compute fingerprint from double values already in cur[0..n-1].
 * buf must point to an allocation of at least 2*n doubles;
 * cur must equal buf or buf+n.
 */
LIBXS_API_INTERN void internal_libxs_fprint_core(
  libxs_fprint_t* info, double* buf, double* cur, int n, int kmax)
{
  const double invh = 1 < n ? (double)(n - 1) : 1.0;
  const double h = 1 < n ? 1.0 / (n - 1) : 1.0;
  double *prv = (cur == buf) ? buf + n : buf;
  int k, i;
  { double l2acc = 0, l2comp = 0, l1acc = 0, l1comp = 0;
    double macc = 0, mcomp = 0, amax = 0;
    for (i = 0; i < n; ++i) {
      const double a = cur[i] < 0 ? -cur[i] : cur[i];
      libxs_neumaier_sum(cur[i] * cur[i], &l2acc, &l2comp);
      libxs_neumaier_sum(cur[i], &macc, &mcomp);
      libxs_neumaier_sum(a, &l1acc, &l1comp);
      if (a > amax) amax = a;
    }
    info->l2[0] = sqrt(l2acc * h);
    info->l1[0] = l1acc * h;
    info->linf[0] = amax;
    info->mean[0] = macc / n;
    info->acc_sq[0] = l2acc;
    info->acc_abs[0] = l1acc;
    info->acc_sum[0] = macc;
    info->nk[0] = n;
    info->tail[0] = cur[n > 0 ? n - 1 : 0];
    info->head[0] = cur[0];
  }
  for (k = 1; k <= kmax; ++k) {
    const int nk = n - k;
    double *tmp, l2acc = 0, l2comp = 0, l1acc = 0, l1comp = 0;
    double macc = 0, mcomp = 0, amax = 0;
    double scale;
    tmp = prv; prv = cur; cur = tmp;
    for (i = 0; i < nk; ++i) cur[i] = prv[i + 1] - prv[i];
    for (i = 0; i < nk; ++i) {
      const double a = cur[i] < 0 ? -cur[i] : cur[i];
      libxs_neumaier_sum(cur[i] * cur[i], &l2acc, &l2comp);
      libxs_neumaier_sum(cur[i], &macc, &mcomp);
      libxs_neumaier_sum(a, &l1acc, &l1comp);
      if (a > amax) amax = a;
    }
    info->acc_sq[k] = l2acc;
    info->acc_abs[k] = l1acc;
    info->acc_sum[k] = macc;
    info->nk[k] = nk;
    info->tail[k] = cur[nk > 0 ? nk - 1 : 0];
    info->head[k] = cur[0];
    scale = pow(invh, k);
    info->l2[k] = sqrt(l2acc * h) * scale;
    info->l1[k] = l1acc * h * scale;
    info->linf[k] = amax * scale;
    info->mean[k] = (nk > 0) ? (macc / nk) * scale : 0;
  }
}


/** Convert typed data with stride to double array dst[0..n-1]. */
#define LIBXS_FPRINT_LOAD(TYPE, SRC, STRIDE, N, DST) { \
  const TYPE *const fprint_load_p_ = (const TYPE*)(SRC); \
  const size_t fprint_load_s_ = (STRIDE); int fprint_load_i_; \
  for (fprint_load_i_ = 0; fprint_load_i_ < (N); ++fprint_load_i_) { \
    (DST)[fprint_load_i_] = \
      (double)fprint_load_p_[fprint_load_i_ * fprint_load_s_]; \
  } \
}

LIBXS_API_INTERN int internal_libxs_fprint_load(
  double* dst, libxs_data_t datatype,
  const void* data, size_t stride, int n)
{
  int result = EXIT_SUCCESS;
  switch ((int)datatype) {
    case LIBXS_DATATYPE_F64: LIBXS_FPRINT_LOAD(double, data, stride, n, dst) break;
    case LIBXS_DATATYPE_F32: LIBXS_FPRINT_LOAD(float, data, stride, n, dst) break;
    case LIBXS_DATATYPE_I64: LIBXS_FPRINT_LOAD(long long, data, stride, n, dst) break;
    case LIBXS_DATATYPE_U64: LIBXS_FPRINT_LOAD(unsigned long long, data, stride, n, dst) break;
    case LIBXS_DATATYPE_I32: LIBXS_FPRINT_LOAD(int, data, stride, n, dst) break;
    case LIBXS_DATATYPE_U32: LIBXS_FPRINT_LOAD(unsigned int, data, stride, n, dst) break;
    case LIBXS_DATATYPE_I16: LIBXS_FPRINT_LOAD(short, data, stride, n, dst) break;
    case LIBXS_DATATYPE_U16: LIBXS_FPRINT_LOAD(unsigned short, data, stride, n, dst) break;
    case LIBXS_DATATYPE_I8:  LIBXS_FPRINT_LOAD(signed char, data, stride, n, dst) break;
    case LIBXS_DATATYPE_U8:  LIBXS_FPRINT_LOAD(unsigned char, data, stride, n, dst) break;
    default: result = EXIT_FAILURE; break;
  }
  return result;
}

#undef LIBXS_FPRINT_LOAD


/**
 * Squared L2 norm of sum_i a[i] b_{i,m}: the product of two Bernstein
 * polynomials of degree m has degree 2m, and its coefficient s weighs the
 * pairs i + j = s by the hypergeometric C(m,i) C(m,j) / C(2m,s), which sums
 * to one; each is integrated over [0,1] to 1/(2m+1). The weights are built
 * outward from their mode, so they shrink and cannot overflow.
 */
LIBXS_API_INTERN double internal_libxs_bernstein_sq(const double a[], int m, double tol)
{
  double acc = 0, comp = 0;
  int s;
  for (s = 0; s <= 2 * m; ++s) {
    const int lo = LIBXS_MAX(0, s - m), hi = LIBXS_MIN(m, s);
    const int mode = LIBXS_CLMP((int)(((double)s + 1) * ((double)m + 1)
      / (2.0 * (double)m + 2)), lo, hi);
    double sum = a[mode] * a[s - mode], wsum = 1, w = 1;
    int i;
    for (i = mode; i < hi && tol <= w; ++i) {
      w *= ((double)(m - i) * (double)(s - i))
        / ((double)(i + 1) * (double)(m - s + i + 1));
      sum += w * a[i + 1] * a[s - i - 1];
      wsum += w;
    }
    w = 1;
    for (i = mode; i > lo && tol <= w; --i) {
      w *= ((double)i * (double)(m - s + i))
        / ((double)(m - i + 1) * (double)(s - i + 1));
      sum += w * a[i - 1] * a[s - i + 1];
      wsum += w;
    }
    libxs_neumaier_sum(sum / wsum, &acc, &comp);
  }
  return (0 < acc ? acc : 0) / (2.0 * (double)m + 1);
}


/* Bernstein derivative norms of x[0..n-1] for k = 0..kmax; work holds n doubles */
LIBXS_API_INTERN void internal_libxs_fprint_bernstein(double norms[], const double x[],
  int n, int kmax, double work[])
{
  const int degree = n - 1;
  const double invh = (double)LIBXS_MAX(degree, 1);
  const double tol = (n <= LIBXS_FPRINT_BANDED ? 0 : 1E-17);
  double scale = 1;
  int k, i;
  for (i = 0; i < n; ++i) work[i] = x[i];
  for (k = 0; k <= kmax; ++k) {
    const int m = degree - k;
    if (0 < k && 0 <= m) { /* derivative-scaled differences, one order up */
      for (i = 0; i <= m; ++i) work[i] = (work[i + 1] - work[i]) * invh;
      scale *= (double)(m + 1) / invh;
    }
    norms[k] = (0 <= m ? scale * sqrt(internal_libxs_bernstein_sq(work, m, tol)) : 0);
  }
}


LIBXS_API int libxs_fprint(libxs_fprint_t* info,
  libxs_data_t datatype, const void* data,
  int ndims, const size_t shape[], const size_t stride[],
  int order, int axis, int smooth, unsigned int flags)
{
  int result = EXIT_SUCCESS;
  LIBXS_ASSERT(NULL != info && NULL != data && 0 < ndims);
  LIBXS_ASSERT(NULL != shape);
  memset(info, 0, sizeof(*info));
  info->datatype = datatype;
  if (LIBXS_DATATYPE_UNKNOWN == (int)datatype) {
    static const libxs_data_t probes[] = {
      LIBXS_DATATYPE_F64, LIBXS_DATATYPE_F32,
      LIBXS_DATATYPE_I64, LIBXS_DATATYPE_U64,
      LIBXS_DATATYPE_I32, LIBXS_DATATYPE_U32,
      LIBXS_DATATYPE_I16, LIBXS_DATATYPE_U16,
      LIBXS_DATATYPE_I8,  LIBXS_DATATYPE_U8
    };
    const size_t nbytes = shape[0];
    double best_decay = 1e30;
    libxs_data_t best_type = LIBXS_DATATYPE_U8;
    int found = 0, p;
    for (p = 0; p < (int)(sizeof(probes) / sizeof(*probes)); ++p) {
      const size_t tw = LIBXS_TYPESIZE((int)probes[p]);
      if (0 != tw && 0 == nbytes % tw && nbytes / tw > 1) {
        libxs_fprint_t fp;
        const size_t ne = nbytes / tw;
        int r = libxs_fprint(&fp, probes[p], data, 1, &ne, NULL, order, axis, smooth, flags);
        if (EXIT_SUCCESS == r && fp.l2[0] == fp.l2[0] && 0 < fp.l2[0]
          && fp.linf[0] == fp.linf[0])
        {
          if (LIBXS_ENUM_IS_FLOAT(probes[p]) && fp.linf[0] < 1e-37) continue;
          { const double decay = libxs_fprint_decay(&fp);
            if (decay == decay
              && (decay < best_decay
                || (decay == best_decay
                  && tw < (size_t)LIBXS_TYPESIZE((int)best_type))))
            {
              best_decay = decay;
              best_type = probes[p];
              *info = fp;
              found = 1;
            }
          }
        }
      }
    }
    if (0 != found && best_decay == best_decay) info->datatype = best_type;
    else result = EXIT_FAILURE;
  }
  else if (0 != (flags & LIBXS_FPRINT_PERAXIS) && 0 <= axis && axis < ndims && 1 < ndims) {
    /* Per-axis mode: fingerprint along 'axis', max-reduce over others. */
    const size_t typesize = LIBXS_TYPESIZE((int)datatype);
    const size_t n_axis = shape[axis];
    size_t s_axis;
    size_t ngrid = 1;
    int d;
    if (NULL != stride) {
      s_axis = stride[axis];
    }
    else {
      s_axis = 1;
      for (d = 0; d < axis; ++d) s_axis *= shape[d];
    }
    if (0 < (int)n_axis) {
      for (d = 0; d < ndims; ++d) {
        if (d != axis) ngrid *= shape[d];
      }
      { /* Iterate over all positions in the non-axis grid. */
        size_t gi;
        int first = 1;
        double qsq[LIBXS_FPRINT_MAXORDER + 1], qsum[LIBXS_FPRINT_MAXORDER + 1];
        double wsum = 0;
        memset(qsq, 0, sizeof(qsq));
        memset(qsum, 0, sizeof(qsum));
        for (gi = 0; gi < ngrid && EXIT_SUCCESS == result; ++gi) {
          /* Compute byte offset for grid position gi (mixed-radix). */
          size_t offset = 0, rem = gi;
          double wline = 1; /* trapezoid weight of this line */
          for (d = ndims - 1; d >= 0; --d) {
            size_t sd, coord;
            if (d == axis) continue;
            coord = rem % shape[d];
            rem /= shape[d];
            if (1 < shape[d] && (0 == coord || shape[d] - 1 == coord)) wline *= 0.5;
            if (NULL != stride) sd = stride[d];
            else { int dd; sd = 1; for (dd = 0; dd < d; ++dd) sd *= shape[dd]; }
            offset += coord * sd * typesize;
          }
          { /* 1D fprint along axis at this grid position. */
            libxs_fprint_t fp1;
            result = libxs_fprint(&fp1, datatype, (const char*)data + offset,
              1, &n_axis, &s_axis, order, 0, smooth, flags & ~LIBXS_FPRINT_PERAXIS);
            if (EXIT_SUCCESS == result) {
              int k;
              for (k = 0; k <= fp1.order; ++k) {
                const double e = 0.5 * (k - 1), a = fp1.head[k], b = fp1.tail[k];
                qsq[k] += wline * (fp1.acc_sq[k] + e * (a * a + b * b));
                qsum[k] += wline * (fp1.acc_sum[k] + e * (a + b));
              }
              wsum += wline;
              if (0 != first) { *info = fp1; first = 0; }
              else {
                for (k = 0; k <= fp1.order; ++k) {
                  if (fp1.linf[k] > info->linf[k]) info->linf[k] = fp1.linf[k];
                  if (fp1.l2[k] > info->l2[k]) info->l2[k] = fp1.l2[k];
                  if (fp1.l1[k] > info->l1[k]) info->l1[k] = fp1.l1[k];
                  info->mean[k] += fp1.mean[k];
                }
                if (fp1.order > info->order) info->order = fp1.order;
                if (fp1.n > info->n) info->n = fp1.n;
              }
            }
          }
        }
        if (EXIT_SUCCESS == result && 1 < ngrid) {
          int k;
          for (k = 0; k <= info->order; ++k) info->mean[k] /= (double)ngrid;
        }
        if (EXIT_SUCCESS == result && 0 < wsum) { /* end terms are folded into the sums */
          int k;
          for (k = 0; k <= info->order; ++k) {
            info->acc_sq[k] = qsq[k] / wsum;
            info->acc_sum[k] = qsum[k] / wsum;
            info->head[k] = info->tail[k] = 0;
          }
        }
      }
    }
  }
  else if (1 == ndims) {
    const size_t s = (NULL != stride ? stride[0] : 1);
    const int n = (int)shape[0];
    int kmax, pool = 0;
    double *buf, *cur;
    if (0 < n) {
      kmax = LIBXS_MIN(order, n - 1);
      kmax = LIBXS_MIN(kmax, LIBXS_FPRINT_MAXORDER);
      if (0 > kmax) kmax = 0;
      info->order = kmax; info->n = n;
      buf = (double*)LIBXS_MATH_MALLOC(2 * (size_t)n * sizeof(double), pool);
      if (NULL == buf) result = EXIT_FAILURE;
      else {
        cur = buf;
        result = internal_libxs_fprint_load(cur, datatype, data, s, n);
        if (EXIT_SUCCESS != result) {
          static int error_once = 0;
          if (0 != libxs_verbosity
            && 1 == LIBXS_ATOMIC_ADD_FETCH(&error_once, 1, LIBXS_ATOMIC_RELAXED))
          {
            fprintf(stderr, "LIBXS ERROR: libxs_fprint unsupported data-type!\n");
          }
        }
        else {
          if (0 != (flags & LIBXS_FPRINT_SORT)) {
            libxs_sort(cur, n, sizeof(double), libxs_cmp_f64, NULL);
          }
          if (0 < smooth) {
            double *dst = (cur == buf) ? buf + n : buf;
            const int r = smooth < n ? smooth : n - 1;
            int i;
            for (i = 0; i < n; ++i) {
              const int lo = i - r > 0 ? i - r : 0;
              const int hi = i + r < n - 1 ? i + r : n - 1;
              double acc = 0;
              int j;
              for (j = lo; j <= hi; ++j) acc += cur[j];
              dst[i] = acc / (hi - lo + 1);
            }
            cur = dst;
          }
          if (0 != (flags & LIBXS_FPRINT_AUTOCORR)) {
            double *const tmp = (cur == buf) ? buf + n : buf;
            internal_libxs_autocorr(cur, n, 1, tmp, n);
            cur = tmp;
          }
          if (0 != (flags & LIBXS_FPRINT_WITH_BERNSTEIN)) { /* the core overwrites cur */
            int pool_w = 0;
            double *const work = (double*)LIBXS_MATH_MALLOC((size_t)n * sizeof(double), pool_w);
            if (NULL != work) {
              internal_libxs_fprint_bernstein(info->bernstein, cur, n, kmax, work);
              info->nbernstein = kmax + 1;
            }
            LIBXS_MATH_FREE(work, pool_w);
          }
          internal_libxs_fprint_core(info, buf, cur, n, kmax);
        }
      }
      LIBXS_MATH_FREE(buf, pool);
    }
  }
  else {
    /* Hierarchical mode (flags without LIBXS_FPRINT_PERAXIS). */
    const size_t nouter = shape[ndims - 1];
    size_t souter;
    const size_t typesize = LIBXS_TYPESIZE((int)datatype);
    size_t j;
    libxs_fprint_t child;
    double *scalars, *buf, *cur;
    int kmax, pool_s = 0, pool_b = 0;
    if (NULL != stride) {
      souter = stride[ndims - 1];
    }
    else {
      size_t p = 1;
      int dd;
      for (dd = 0; dd + 1 < ndims; ++dd) p *= shape[dd];
      souter = p;
    }
    if (0 < (int)nouter) {
      scalars = (double*)LIBXS_MATH_MALLOC(nouter * sizeof(double), pool_s);
      if (NULL == scalars) result = EXIT_FAILURE;
      for (j = 0; j < nouter && EXIT_SUCCESS == result; ++j) {
        const void* slice = (const char*)data + j * souter * typesize;
        double snorm = 0, scomp = 0, wk = 1.0;
        int k;
        result = libxs_fprint(&child, datatype, slice,
          ndims - 1, shape, stride, order, axis, smooth, flags);
        for (k = 0; k <= child.order; ++k) {
          if (0 < k) wk /= k;
          libxs_neumaier_sum(wk * child.l2[k] * child.l2[k], &snorm, &scomp);
        }
        scalars[j] = sqrt(snorm);
      }
      if (EXIT_SUCCESS == result) {
        kmax = LIBXS_MIN(order, (int)nouter - 1);
        kmax = LIBXS_MIN(kmax, LIBXS_FPRINT_MAXORDER);
        if (0 > kmax) kmax = 0;
        info->order = kmax; info->n = (int)nouter;
        buf = (double*)LIBXS_MATH_MALLOC(2 * nouter * sizeof(double), pool_b);
        if (NULL != buf) {
          cur = buf;
          for (j = 0; j < nouter; ++j) cur[j] = scalars[j];
          internal_libxs_fprint_core(info, buf, cur, (int)nouter, kmax);
          LIBXS_MATH_FREE(buf, pool_b);
        }
        else result = EXIT_FAILURE;
      }
      LIBXS_MATH_FREE(scalars, pool_s);
    }
  }
  return result;
}


LIBXS_API double libxs_fprint_diff(
  const libxs_fprint_t* a, const libxs_fprint_t* b,
  const double weights[])
{
  int k, kmax;
  double acc = 0, comp = 0, wk = 1.0;
  LIBXS_ASSERT(NULL != a && NULL != b);
  kmax = LIBXS_MIN(a->order, b->order);
  for (k = 0; k <= kmax; ++k) {
    const double dl2 = a->l2[k] - b->l2[k];
    const double dm = a->mean[k] - b->mean[k];
    const double db = (k < a->nbernstein && k < b->nbernstein
      ? a->bernstein[k] - b->bernstein[k] : 0);
    if (NULL != weights) wk = weights[k];
    else if (0 < k) wk /= k; /* 1/k! */
    libxs_neumaier_sum(wk * (dl2 * dl2 + dm * dm + db * db), &acc, &comp);
  }
  return sqrt(acc);
}


LIBXS_API int libxs_fprint_quad(const libxs_fprint_t* info, int k,
  double* l2, double* mean)
{
  int result = EXIT_FAILURE;
  if (NULL != info && 0 <= k && k <= info->order && k <= LIBXS_FPRINT_MAXORDER
    && 0 < info->nk[k] && 1 < info->n)
  {
    const double h = 1.0 / (info->n - 1), e = 0.5 * (k - 1);
    const double scale = (0 < k ? pow((double)(info->n - 1), k) : 1.0);
    const double a = info->head[k], b = info->tail[k];
    if (NULL != l2) {
      const double sq = h * (info->acc_sq[k] + e * (a * a + b * b));
      *l2 = (0 < sq ? sqrt(sq) : 0) * scale;
    }
    if (NULL != mean) *mean = h * (info->acc_sum[k] + e * (a + b)) * scale;
    result = EXIT_SUCCESS;
  }
  return result;
}


LIBXS_API double libxs_fprint_zdiff(
  const libxs_fprint_t* a, const libxs_fprint_t* b)
{
  double result = -1, acc = 0, comp = 0;
  double na[LIBXS_FPRINT_MAXORDER + 1], nb[LIBXS_FPRINT_MAXORDER + 1];
  double ma[LIBXS_FPRINT_MAXORDER + 1], mb[LIBXS_FPRINT_MAXORDER + 1];
  int kmax, k, nz = 0, unbounded = 0, held = 1;
  LIBXS_ASSERT(NULL != a && NULL != b);
  kmax = LIBXS_MIN(a->order, b->order);
  for (k = 0; k <= kmax && 0 != held; ++k) {
    if (EXIT_SUCCESS != libxs_fprint_quad(a, k, na + k, ma + k)
      || EXIT_SUCCESS != libxs_fprint_quad(b, k, nb + k, mb + k))
    {
      held = 0;
    }
  }
  if (2 <= kmax && 0 != held) {
    const double ha = 1.0 / (a->n - 1), hb = 1.0 / (b->n - 1);
    const double hh = (ha * ha + hb * hb) / 12;
    for (k = 0; k + 2 <= kmax; ++k) {
      const double n0 = LIBXS_MAX(na[k], nb[k]);
      const double n1 = LIBXS_MIN(na[k + 1], nb[k + 1]);
      const double n2 = LIBXS_MIN(na[k + 2], nb[k + 2]);
      const double e = hh * ((0 < n0 ? n1 * n1 / n0 : 0) + (1 + 0.5 * k) * n2);
      const double dn = na[k] - nb[k], dm = ma[k] - mb[k];
      if (0 < e) {
        libxs_neumaier_sum((dn * dn + dm * dm) / (e * e), &acc, &comp);
        nz += 2;
      }
      else if (0 != dn || 0 != dm) unbounded = 1;
    }
    if (0 != unbounded) result = DBL_MAX;
    else result = (0 < nz ? sqrt(acc / nz) : 0);
  }
  return result;
}


LIBXS_API double libxs_fprint_raw(
  const libxs_fprint_t* info, int k, double value)
{
  if (0 < k && 1 < info->n) {
    const double h = 1.0 / (info->n - 1);
    int i;
    for (i = 0; i < k; ++i) value *= h;
  }
  return value;
}


LIBXS_API double libxs_fprint_decay(const libxs_fprint_t* info)
{
  double result = 1e30;
  LIBXS_ASSERT(NULL != info);
  if (0 < info->order && 0 < info->l2[0] && 1 < info->n) {
    const int k = LIBXS_MIN(info->order, LIBXS_FPRINT_MAXORDER);
    result = pow(info->l2[k] / info->l2[0], 1.0 / k) / (info->n - 1);
  }
  return result;
}


LIBXS_API int libxs_fprint_bernstein(double norms[], libxs_data_t datatype,
  const void* data, int n, int order)
{
  int result = EXIT_FAILURE, pool = 0;
  if (NULL != norms && NULL != data && 0 < n) {
    double *const buf = (double*)LIBXS_MATH_MALLOC(2 * (size_t)n * sizeof(double), pool);
    if (NULL != buf) result = internal_libxs_fprint_load(buf, datatype, data, 1, n);
    if (EXIT_SUCCESS == result) {
      internal_libxs_fprint_bernstein(norms, buf, n,
        LIBXS_CLMP(order, 0, LIBXS_FPRINT_MAXORDER), buf + n);
    }
    LIBXS_MATH_FREE(buf, pool);
  }
  return result;
}


LIBXS_API int libxs_fprint_bernstein_diff(double* dist, libxs_data_t datatype,
  const void* a, int na, const void* b, int nb, int order, const double weights[])
{
  int result = EXIT_FAILURE, pool = 0;
  if (NULL != dist && NULL != a && NULL != b && 0 < na && 0 < nb) {
    const int lower = LIBXS_MIN(na, nb), upper = LIBXS_MAX(na, nb), degree = upper - 1;
    const int kmax = LIBXS_CLMP(order, 0, LIBXS_FPRINT_MAXORDER);
    const double tol = (upper <= LIBXS_FPRINT_BANDED ? 0 : 1E-17);
    double *const buf = (double*)LIBXS_MATH_MALLOC(2 * (size_t)upper * sizeof(double), pool);
    if (NULL != buf) {
      result = internal_libxs_fprint_load(buf, datatype, na <= nb ? a : b, 1, lower);
    }
    if (EXIT_SUCCESS == result) {
      result = internal_libxs_fprint_load(buf + upper, datatype, na <= nb ? b : a, 1, upper);
    }
    if (EXIT_SUCCESS == result) {
      double *const d = buf, *const e = buf + upper, acc = 0, comp = 0, scale = 1, w = 1;
      int p, i, k;
      for (p = lower - 1; p < degree; ++p) { /* elevate from degree p to p + 1 */
        d[p + 1] = d[p];
        for (i = p; 0 < i; --i) {
          d[i] = ((double)i * d[i - 1] + (double)(p + 1 - i) * d[i]) / (double)(p + 1);
        }
      }
      for (i = 0; i < upper; ++i) d[i] -= e[i];
      for (k = 0; k <= kmax && k <= degree; ++k) {
        if (0 < k) { /* B^(k) has coefficients n!/(n-k)! times the k-th differences */
          for (i = 0; i <= degree - k; ++i) d[i] = d[i + 1] - d[i];
          scale *= (double)(degree - k + 1);
          w = (NULL != weights ? weights[k] : w / k);
        }
        else if (NULL != weights) w = weights[0];
        libxs_neumaier_sum(w * scale * scale * internal_libxs_bernstein_sq(d, degree - k, tol),
          &acc, &comp);
      }
      *dist = sqrt(0 < acc ? acc : 0);
    }
    LIBXS_MATH_FREE(buf, pool);
  }
  return result;
}


LIBXS_API int libxs_fprint_partial(libxs_fprint_t* info,
  libxs_data_t datatype, const void* data, int n, int order)
{
  int result = EXIT_FAILURE;
  int kmax, k, i, pool = 0, first;
  double *buf = NULL, *cur, *prv, *tmp;
  if (NULL != info && NULL != data && n >= 1) {
    first = (0 == info->n);
    if (0 != first) {
      memset(info, 0, sizeof(*info));
      info->datatype = datatype;
    }
    kmax = LIBXS_MIN(order, LIBXS_FPRINT_MAXORDER);
    if (kmax > info->order || 0 != first) info->order = kmax;
    else kmax = LIBXS_CLMP(info->order, 0, LIBXS_FPRINT_MAXORDER);
    buf = (double*)LIBXS_MATH_MALLOC(2 * (size_t)(n + 1) * sizeof(double), pool);
    if (NULL != buf) {
      cur = buf;
      result = internal_libxs_fprint_load(cur, datatype, data, 1, n);
    }
    if (EXIT_SUCCESS == result) {
      double raw_linf[LIBXS_FPRINT_MAXORDER + 1];
      if (0 != first) {
        for (k = 0; k <= kmax; ++k) raw_linf[k] = 0;
      }
      else {
        const double prev_invh = info->n > 1
          ? (double)(info->n - 1) : 1.0;
        raw_linf[0] = info->linf[0];
        for (k = 1; k <= kmax; ++k) {
          const double prev_scale = pow(prev_invh, k);
          raw_linf[k] = (prev_scale > 0)
            ? info->linf[k] / prev_scale : 0;
        }
      }
      prv = buf + n + 1;
      { int prev_nk = n;
        double saved_tail[LIBXS_FPRINT_MAXORDER + 1];
        for (k = 0; k <= kmax; ++k) saved_tail[k] = info->tail[k];
        for (k = 0; k <= kmax; ++k) {
          int nk;
          if (k > 0) {
            tmp = prv; prv = cur; cur = tmp;
            nk = prev_nk - 1;
            if (0 == first) {
              const double d0 = prv[0] - saved_tail[k - 1];
              for (i = 0; i < nk; ++i) cur[i + 1] = prv[i + 1] - prv[i];
              cur[0] = d0;
              ++nk;
            }
            else {
              for (i = 0; i < nk; ++i) cur[i] = prv[i + 1] - prv[i];
            }
          }
          else {
            nk = n;
          }
          if (0 == info->nk[k] && 0 < nk) info->head[k] = cur[0];
          for (i = 0; i < nk; ++i) {
            const double v = cur[i];
            const double a = v < 0 ? -v : v;
            info->acc_sq[k] += v * v;
            info->acc_abs[k] += a;
            info->acc_sum[k] += v;
            if (a > raw_linf[k]) raw_linf[k] = a;
          }
          info->nk[k] += nk;
          info->tail[k] = (nk > 0) ? cur[nk - 1] : info->tail[k];
          prev_nk = nk;
        }
      }
      info->n += n;
      { const double h = info->n > 1 ? 1.0 / (info->n - 1) : 1.0;
        const double invh = info->n > 1 ? (double)(info->n - 1) : 1.0;
        for (k = 0; k <= kmax; ++k) {
          if (info->nk[k] > 0) {
            const double scale = (k > 0) ? pow(invh, k) : 1.0;
            info->l2[k] = sqrt(info->acc_sq[k] * h) * scale;
            info->l1[k] = info->acc_abs[k] * h * scale;
            info->linf[k] = raw_linf[k] * scale;
            info->mean[k] = (info->acc_sum[k] / info->nk[k]) * scale;
          }
        }
      }
    }
    LIBXS_MATH_FREE(buf, pool);
  }
  return result;
}


LIBXS_API int libxs_fprint_join(libxs_fprint_t* output,
  const libxs_fprint_t* a, const libxs_fprint_t* b)
{
  int result = EXIT_FAILURE;
  if (NULL != output && NULL != a && NULL != b) {
    memset(output, 0, sizeof(*output));
    { const int kmax = LIBXS_MIN(a->order, b->order);
      output->order = kmax;
      output->n = a->n + b->n;
      output->datatype = a->datatype;
      if (output->n >= 2) {
        const double h = 1.0 / (output->n - 1);
        const double invh = (double)(output->n - 1);
        int k;
        for (k = 0; k <= kmax; ++k) {
          const double sq = a->acc_sq[k] + b->acc_sq[k];
          const double ab = a->acc_abs[k] + b->acc_abs[k];
          const double sm = a->acc_sum[k] + b->acc_sum[k];
          const int nk_total = a->nk[k] + b->nk[k];
          const double scale = (k > 0) ? pow(invh, k) : 1.0;
          double raw_a, raw_b, raw_max;
          output->acc_sq[k] = sq;
          output->acc_abs[k] = ab;
          output->acc_sum[k] = sm;
          output->nk[k] = nk_total;
          output->head[k] = (0 < a->nk[k] ? a->head[k] : b->head[k]);
          output->tail[k] = (0 < b->nk[k] ? b->tail[k] : a->tail[k]);
          if (k > 0) {
            const double sa = (a->n > 1)
              ? pow((double)(a->n - 1), k) : 1.0;
            const double sb = (b->n > 1)
              ? pow((double)(b->n - 1), k) : 1.0;
            raw_a = (sa > 0) ? a->linf[k] / sa : 0;
            raw_b = (sb > 0) ? b->linf[k] / sb : 0;
          }
          else {
            raw_a = a->linf[0];
            raw_b = b->linf[0];
          }
          raw_max = raw_a > raw_b ? raw_a : raw_b;
          output->linf[k] = raw_max * scale;
          if (nk_total > 0) {
            output->l2[k] = sqrt(sq * h) * scale;
            output->l1[k] = ab * h * scale;
            output->mean[k] = (sm / nk_total) * scale;
          }
        }
        result = EXIT_SUCCESS;
      }
    }
  }
  return result;
}


LIBXS_API double libxs_binom(double t, int k)
{
  double result = 1.0;
  int i;
  for (i = 0; i < k; ++i) result *= (t - i) / (i + 1);
  return result;
}


LIBXS_API double libxs_dist2(const double* a, const double* b, int n)
{
  double d = 0;
  int i;
  for (i = 0; i < n; ++i) {
    const double di = a[i] - b[i];
    d += di * di;
  }
  return d;
}
