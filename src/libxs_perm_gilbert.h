/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/

LIBXS_EXTERN_C typedef struct internal_libxs_gilbert_leg_t {
  int axis, len;
} internal_libxs_gilbert_leg_t;

/* Box of cells: an origin and three axis-aligned legs, the major one first. */
LIBXS_EXTERN_C typedef struct internal_libxs_gilbert_box_t {
  internal_libxs_gilbert_leg_t leg[3];
  int origin[3];
} internal_libxs_gilbert_box_t;


LIBXS_API_INLINE internal_libxs_gilbert_leg_t internal_libxs_gilbert_leg(int axis, int len)
{
  internal_libxs_gilbert_leg_t result;
  result.axis = axis;
  result.len = len;
  return result;
}


LIBXS_API_INLINE internal_libxs_gilbert_leg_t internal_libxs_gilbert_neg(
  internal_libxs_gilbert_leg_t leg)
{
  const internal_libxs_gilbert_leg_t result = internal_libxs_gilbert_leg(leg.axis, -leg.len);
  return result;
}


/**
 * First part of a leg. The floor (not C's truncation) lets a backward leg split
 * off the larger part, and an even first part (where asked) keeps the end of one
 * sub-curve next to the start of the following one.
 */
LIBXS_API_INLINE int internal_libxs_gilbert_half(int len, int even)
{
  int result = (0 <= len ? (len / 2) : -((1 - len) / 2));
  if (0 != even && 2 < LIBXS_ABS(len) && 0 != LIBXS_MOD2(LIBXS_ABS(result), 2)) {
    result += LIBXS_SIGN(len);
  }
  return result;
}


/* Shifts are along the legs of the parent box, in its leg order. */
LIBXS_API_INLINE void internal_libxs_gilbert_sub(internal_libxs_gilbert_box_t* sub,
  const internal_libxs_gilbert_box_t* box, int sa, int sb, int sc,
  internal_libxs_gilbert_leg_t major, internal_libxs_gilbert_leg_t minor,
  internal_libxs_gilbert_leg_t third)
{
  int i;
  for (i = 0; i < 3; ++i) sub->origin[i] = box->origin[i];
  sub->origin[box->leg[0].axis] += sa;
  sub->origin[box->leg[1].axis] += sb;
  sub->origin[box->leg[2].axis] += sc;
  sub->leg[0] = major;
  sub->leg[1] = minor;
  sub->leg[2] = third;
}


/* Sub-boxes in curve order; 2D keeps its own rules, which guarantee unit steps. */
LIBXS_API_INLINE int internal_libxs_gilbert_split(internal_libxs_gilbert_box_t sub[5],
  const internal_libxs_gilbert_box_t* box, int ndims)
{
  const internal_libxs_gilbert_leg_t a = box->leg[0], b = box->leg[1], c = box->leg[2];
  const uint64_t w = (uint64_t)LIBXS_ABS(a.len), h = (uint64_t)LIBXS_ABS(b.len);
  const uint64_t d = (uint64_t)LIBXS_ABS(c.len);
  const int along = (2 * w > 3 * h && (3 != ndims || 2 * w > 3 * d));
  const int a2 = internal_libxs_gilbert_half(a.len, 3 == ndims || 0 != along);
  const int b2 = internal_libxs_gilbert_half(b.len, 3 == ndims || 0 == along);
  const int c2 = internal_libxs_gilbert_half(c.len, 3 == ndims);
  const internal_libxs_gilbert_leg_t a0 = internal_libxs_gilbert_leg(a.axis, a2);
  const internal_libxs_gilbert_leg_t a1 = internal_libxs_gilbert_leg(a.axis, a.len - a2);
  const internal_libxs_gilbert_leg_t b0 = internal_libxs_gilbert_leg(b.axis, b2);
  const internal_libxs_gilbert_leg_t b1 = internal_libxs_gilbert_leg(b.axis, b.len - b2);
  const internal_libxs_gilbert_leg_t c0 = internal_libxs_gilbert_leg(c.axis, c2);
  const internal_libxs_gilbert_leg_t c1 = internal_libxs_gilbert_leg(c.axis, c.len - c2);
  const int ea = a.len - LIBXS_SIGN(a.len), eb = b2 - LIBXS_SIGN(b.len);
  int result;
  if (0 != along) {
    internal_libxs_gilbert_sub(sub + 0, box, 0, 0, 0, a0, b, c);
    internal_libxs_gilbert_sub(sub + 1, box, a2, 0, 0, a1, b, c);
    result = 2;
  }
  else if (3 != ndims) {
    internal_libxs_gilbert_sub(sub + 0, box, 0, 0, 0, b0, a0, c);
    internal_libxs_gilbert_sub(sub + 1, box, 0, b2, 0, a, b1, c);
    internal_libxs_gilbert_sub(sub + 2, box, ea, eb, 0,
      internal_libxs_gilbert_neg(b0), internal_libxs_gilbert_neg(a1), c);
    result = 3;
  }
  else if (3 * h > 4 * d) {
    internal_libxs_gilbert_sub(sub + 0, box, 0, 0, 0, b0, c, a0);
    internal_libxs_gilbert_sub(sub + 1, box, 0, b2, 0, a, b1, c);
    internal_libxs_gilbert_sub(sub + 2, box, ea, eb, 0,
      internal_libxs_gilbert_neg(b0), c, internal_libxs_gilbert_neg(a1));
    result = 3;
  }
  else if (3 * d > 4 * h) {
    internal_libxs_gilbert_sub(sub + 0, box, 0, 0, 0, c0, a0, b);
    internal_libxs_gilbert_sub(sub + 1, box, 0, 0, c2, a, b, c1);
    internal_libxs_gilbert_sub(sub + 2, box, ea, 0, c2 - LIBXS_SIGN(c.len),
      internal_libxs_gilbert_neg(c0), internal_libxs_gilbert_neg(a1), b);
    result = 3;
  }
  else {
    const int ec = c.len - LIBXS_SIGN(c.len);
    internal_libxs_gilbert_sub(sub + 0, box, 0, 0, 0, b0, c0, a0);
    internal_libxs_gilbert_sub(sub + 1, box, 0, b2, 0, c, a0, b1);
    internal_libxs_gilbert_sub(sub + 2, box, 0, eb, ec,
      a, internal_libxs_gilbert_neg(b0), internal_libxs_gilbert_neg(c1));
    internal_libxs_gilbert_sub(sub + 3, box, ea, b2, ec,
      internal_libxs_gilbert_neg(c), internal_libxs_gilbert_neg(a1), b1);
    internal_libxs_gilbert_sub(sub + 4, box, ea, eb, 0,
      internal_libxs_gilbert_neg(b0), c0, internal_libxs_gilbert_neg(a1));
    result = 5;
  }
  return result;
}


/* Leg along which a box is a run of cells, or -1 if the box needs splitting. */
LIBXS_API_INLINE int internal_libxs_gilbert_run(const internal_libxs_gilbert_box_t* box)
{
  int result = 0, n = 0, i;
  for (i = 0; i < 3; ++i) {
    if (1 < LIBXS_ABS(box->leg[i].len)) {
      result = i;
      ++n;
    }
  }
  if (1 < n) result = -1;
  return result;
}


LIBXS_API_INLINE int internal_libxs_gilbert_holds(
  const internal_libxs_gilbert_box_t* box, const int cell[3])
{
  int result = 1, i;
  for (i = 0; i < 3 && 0 != result; ++i) {
    const internal_libxs_gilbert_leg_t leg = box->leg[i];
    const int t = (cell[leg.axis] - box->origin[leg.axis]) * LIBXS_SIGN(leg.len);
    result = (0 <= t && t < LIBXS_ABS(leg.len));
  }
  return result;
}


LIBXS_API_INLINE uint64_t internal_libxs_gilbert_volume(const internal_libxs_gilbert_box_t* box)
{
  const uint64_t result = (uint64_t)LIBXS_ABS(box->leg[0].len)
    * (uint64_t)LIBXS_ABS(box->leg[1].len) * (uint64_t)LIBXS_ABS(box->leg[2].len);
  return result;
}


/* Number of cells, or zero if the shape is unsupported or its cells overflow a rank. */
LIBXS_API_INLINE uint64_t internal_libxs_gilbert_size(const unsigned int shape[], int ndims)
{
  uint64_t result = 0;
  if (NULL != shape && 0 < ndims && ndims <= 3) {
    int i;
    result = 1;
    for (i = 0; i < ndims && 0 != result; ++i) {
      result = ((0 < shape[i] && shape[i] <= (unsigned int)INT_MAX
        && result <= ~(uint64_t)0 / shape[i]) ? (result * shape[i]) : 0);
    }
  }
  return result;
}


/* Cell of the coordinates (unused axes zero), or zero if the coordinates are outside. */
LIBXS_API_INLINE int internal_libxs_gilbert_cell(int cell[3],
  const unsigned int coords[], const unsigned int shape[], int ndims)
{
  int result = (NULL != coords), i;
  for (i = 0; i < 3; ++i) cell[i] = 0;
  for (i = 0; i < ndims && 0 != result; ++i) {
    result = (coords[i] < shape[i]);
    cell[i] = (int)coords[i];
  }
  return result;
}


/* Rank of the cell, or cell of the rank (decode): a box ranks after the cells before it. */
LIBXS_API_INLINE uint64_t internal_libxs_gilbert(int cell[3], uint64_t rank,
  const unsigned int shape[], int ndims, int decode)
{
  internal_libxs_gilbert_box_t box, sub[5];
  internal_libxs_gilbert_leg_t lead;
  uint64_t result = 0;
  int major = 0, run, i;
  for (i = 0; i < 3; ++i) {
    box.leg[i] = internal_libxs_gilbert_leg(i, i < ndims ? (int)shape[i] : 1);
    box.origin[i] = 0;
    if (box.leg[major].len < box.leg[i].len) major = i;
  }
  lead = box.leg[major];
  for (i = major; 0 < i; --i) box.leg[i] = box.leg[i - 1];
  box.leg[0] = lead;
  run = internal_libxs_gilbert_run(&box);
  while (0 > run) {
    const int nsub = internal_libxs_gilbert_split(sub, &box, ndims);
    for (i = 0; i < nsub; ++i) {
      const uint64_t volume = internal_libxs_gilbert_volume(sub + i);
      if (0 != decode ? ((rank - result) < volume)
        : internal_libxs_gilbert_holds(sub + i, cell))
      {
        break;
      }
      result += volume;
    }
    LIBXS_ASSERT(i < nsub);
    box = sub[i];
    run = internal_libxs_gilbert_run(&box);
  }
  lead = box.leg[run];
  if (0 != decode) {
    for (i = 0; i < 3; ++i) cell[i] = box.origin[i];
    cell[lead.axis] += (int)(rank - result) * LIBXS_SIGN(lead.len);
    result = rank;
  }
  else {
    result += (uint64_t)((cell[lead.axis] - box.origin[lead.axis]) * LIBXS_SIGN(lead.len));
  }
  return result;
}


LIBXS_API uint64_t libxs_gilbert(
  const unsigned int coords[], int ndims, const unsigned int shape[])
{
  uint64_t result = 0;
  int cell[3];
  if (0 != internal_libxs_gilbert_size(shape, ndims)
    && 0 != internal_libxs_gilbert_cell(cell, coords, shape, ndims))
  {
    result = internal_libxs_gilbert(cell, 0, shape, ndims, 0);
  }
  return result;
}


LIBXS_API void libxs_gilbert_decode(
  uint64_t code, unsigned int coords[], int ndims, const unsigned int shape[])
{
  if (NULL != coords && code < internal_libxs_gilbert_size(shape, ndims)) {
    int cell[3], i;
    internal_libxs_gilbert(cell, code, shape, ndims, 1);
    for (i = 0; i < ndims; ++i) coords[i] = (unsigned int)cell[i];
  }
}


LIBXS_API int libxs_stratify_gilbert(
  const unsigned int src_coords[], int src_ndims, const unsigned int src_shape[],
  unsigned int dst_coords[], int dst_ndims, const unsigned int dst_shape[])
{
  const uint64_t size = internal_libxs_gilbert_size(src_shape, src_ndims);
  int result = EXIT_FAILURE, cell[3];
  if (NULL != dst_coords && 0 < dst_ndims && dst_ndims < src_ndims && 0 != size
    && size <= internal_libxs_gilbert_size(dst_shape, dst_ndims)
    && 0 != internal_libxs_gilbert_cell(cell, src_coords, src_shape, src_ndims))
  {
    const uint64_t code = internal_libxs_gilbert(cell, 0, src_shape, src_ndims, 0);
    int i;
    internal_libxs_gilbert(cell, code, dst_shape, dst_ndims, 1);
    for (i = 0; i < dst_ndims; ++i) dst_coords[i] = (unsigned int)cell[i];
    result = EXIT_SUCCESS;
  }
  return result;
}
