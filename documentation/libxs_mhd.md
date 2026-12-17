# MetaImage I/O

Header: `libxs_mhd.h`

Read and write image data in the MetaImage (MHD/MHA) format. Files are compatible with ITK, ITK-SNAP, 3D Slicer, ParaView, and similar tools.

## Types

```C
typedef enum libxs_mhd_element_conversion_hint_t {
  LIBXS_MHD_ELEMENT_CONVERSION_DEFAULT,
  LIBXS_MHD_ELEMENT_CONVERSION_MODULUS
} libxs_mhd_element_conversion_hint_t;
```

Hint controlling element conversion behaviour (default clamping vs. modulus mapping).

```C
typedef struct libxs_mhd_element_handler_info_t {
  libxs_data_t type;
  libxs_mhd_element_conversion_hint_t hint;
} libxs_mhd_element_handler_info_t;
```

Destination type and conversion hint, passed to built-in or custom element handlers.

```C
typedef int (*libxs_mhd_element_handler_t)(void* dst,
  const libxs_mhd_element_handler_info_t* dst_info,
  libxs_data_t src_type,
  const void* src, const void* src_min, const void* src_max,
  size_t index, void* context);
```

Per-element callback for reading or converting image data. The value range (`src_min`, `src_max`) is available for scaling. `index` is the logical element index in write/read traversal order, and `context` is user data supplied by the caller.

```C
typedef struct libxs_mhd_info_t {
  size_t ndims;         /* dimensionality */
  size_t ncomponents;   /* interleaved image channels */
  libxs_data_t type;    /* pixel element type */
  size_t header_size;   /* header size in bytes (LOCAL data) */
} libxs_mhd_info_t;
```

Image descriptor populated by `libxs_mhd_read_header` and consumed by read/write.

```C
typedef struct libxs_mhd_write_info_t {
  const libxs_mhd_element_handler_info_t* handler_info;
  libxs_mhd_element_handler_t handler;
  void* handler_context;
  const char* extension_header;
  const void* extension;
  size_t extension_size;
  double range[2];
} libxs_mhd_write_info_t;
```

Optional write parameters (conversion, custom handler, extension data, value range). NULL is accepted for all-defaults, and so is a zero-initialized struct. A `range` with `range[0] < range[1]` is mapped onto the destination type by a scaling conversion, in place of the minimum and maximum found in the data, so images written apart share one scale.

## Element Helpers

```C
int libxs_mhd_element_conversion(void* dst,
  const libxs_mhd_element_handler_info_t* dst_info,
  libxs_data_t src_type,
  const void* src, const void* src_min, const void* src_max,
  size_t index, void* context);
```

Built-in element conversion. Scales values when `src_min` and `src_max` are non-NULL; otherwise clamps to the destination type.

```C
int libxs_mhd_element_comparison(void* dst,
  const libxs_mhd_element_handler_info_t* dst_info,
  libxs_data_t src_type,
  const void* src, const void* src_min, const void* src_max,
  size_t index, void* context);
```

Check an in-memory buffer against file content (element-wise comparison with optional type conversion).

## Type Queries

```C
const char* libxs_mhd_typename(libxs_data_t type,
  const char** ctypename);
```

Return the MHD element-type name (e.g. `"MET_FLOAT"`) for the given `libxs_data_t`. Optionally writes the C type name. Returns NULL for unknown types.

```C
libxs_data_t libxs_mhd_typeinfo(const char elemname[]);
```

Return the `libxs_data_t` for a given MHD element-type string.

## Read

```C
int libxs_mhd_read_header(const char header_filename[],
  size_t filename_max_length, char filename[],
  libxs_mhd_info_t* info, size_t size[],
  char extension[], size_t* extension_size);
```

Parse an MHD header file. `info->ndims` is an in/out parameter (maximum on input, actual on output). `filename` receives the data-file path (may differ from the header when data is stored separately). Extension data is optional: on input, `*extension_size` is the capacity of `extension`; on output, it is the size of the extension record in the file (at most the capacity is read). Returns `EXIT_SUCCESS` or `EXIT_FAILURE`.

```C
int libxs_mhd_read(const char filename[],
  const size_t offset[], const size_t size[],
  const size_t pitch[], const libxs_mhd_info_t* info,
  void* data,
  const libxs_mhd_element_handler_info_t* handler_info,
  libxs_mhd_element_handler_t handler,
  void* handler_context);
```

Read image data into `data`. Optional `handler_info` triggers type conversion; optional `handler` supplies a custom per-element callback (can also serve as a comparison function without allocating a buffer). Returns `EXIT_SUCCESS` or `EXIT_FAILURE`.

## Write

```C
int libxs_mhd_write(const char filename[],
  const size_t offset[], const size_t size[],
  const size_t pitch[], libxs_mhd_info_t* info,
  const void* data,
  const libxs_mhd_write_info_t* write_info);
```

Write image data in the extended MHD format. `info->header_size` is updated on output. Pass NULL for `write_info` when no conversion or extension is needed. Returns `EXIT_SUCCESS` or `EXIT_FAILURE`.

From Fortran (`USE libxs`), the generic `libxs_mhd_write` takes a contiguous array of `REAL(8)`, `REAL(4)`, `INTEGER(4)`, or `INTEGER(8)`, the image extents (first dimension fastest), and optionally the extension as an array of `INTEGER(C_INT8_T)`. It returns zero on success.

```Fortran
status = libxs_mhd_write("blocks.mhd", values, [n], extension)
```

When the environment variable `LIBXS_MHD_PNG` is set and the image is two-dimensional, an uncompressed PNG file is written alongside the MHD output (same base name, `.png` extension). Supported channel counts are 1 (grayscale), 3 (RGB), and 4 (RGBA) at 8-bit depth. Source data of any element type is converted to unsigned 8-bit using the built-in element conversion with automatic min/max scaling, or over `write_info->range` if one is fixed.

```C
int libxs_png_write(const char filename[],
  const size_t size[], const size_t pitch[],
  size_t ncomponents, libxs_data_t type,
  const void* data,
  const libxs_mhd_write_info_t* write_info);
```

Write the same PNG explicitly and without an MHD file: `size` holds width and height, `pitch` the leading dimension (NULL: same as `size`). With a handler in `write_info`, what the handler returns is scaled; the extension is not written. Returns `EXIT_SUCCESS` or `EXIT_FAILURE`.

From Fortran (`USE libxs`), the generic `libxs_png_write` takes a contiguous array of `REAL(8)`, `REAL(4)`, `INTEGER(4)`, or `INTEGER(8)`, the two extents (width first), and optionally the range as two `REAL(8)`. It returns zero on success.

```Fortran
status = libxs_png_write("confidence.png", values, [nx, ny], [0.5d0, 1d0])
```

```C
int libxs_term_write(FILE* stream,
  const size_t size[], const size_t pitch[],
  size_t ncomponents, libxs_data_t type,
  const void* data,
  const libxs_term_info_t* info);
```

Print the same kind of image to a terminal (`stream`, NULL: stdout), scaled
down to `info->columns` character cells per row (zero: 80), each the average of
the pixels it covers. An image narrower than that is not scaled up: one cell
per pixel. `info->mode` selects 24-bit color (`LIBXS_TERM_RGB24`, default) or
256 colors (`LIBXS_TERM_RGB256`), both with two pixels per cell, or plain
characters (`LIBXS_TERM_ASCII`). `info->rewind` moves the cursor up by that
many rows first, which overdraws the previous frame (not in ASCII mode, which
prints no escape sequences). Values are scaled as for `libxs_png_write`, over
`info->range` if one is fixed; alpha is ignored, and a non-finite value shows
as the low end of the range. NULL for `info` takes the defaults. Returns the
number of rows printed (to rewind the next frame), or a negative value on
failure.

`LIBXS_TERM_SIXEL` prints Sixel graphics instead, one pixel per image pixel in
256 colors, for terminals that support it (e.g., Windows Terminal, or VS Code
with `terminal.integrated.enableImages`). Then `info->columns` counts pixels
(zero: the width of the image). The rows an image spans depend on the height
of a character cell in pixels: `LIBXS_TERM_CELL` sets it (`20` or `10x20`;
zero turns overdrawing off), otherwise the terminal is asked once per image or
animation (`info->rewind` of zero), with a reply expected within 100 ms. A
terminal without an answer is not asked again. With a known cell height, the
function returns the rows the image spans and `info->rewind` overdraws it as in
the other modes; otherwise the image is a still one, `info->rewind` is
ignored, and the function returns zero. The query is safe from several
threads: one asks, the others take what is known.

`LIBXS_TERM_KITTY` prints the image with the kitty graphics protocol (e.g.,
kitty, Ghostty, or WezTerm): one pixel per image pixel in 24-bit color, sent in
base64 (`libxs_base64_encode`). Columns, rows, and rewinding are as for Sixel.
The frames of an animation (`info->rewind`) replace the image instead of adding
one per frame.

`LIBXS_TERM_AUTO` prints kitty graphics if the terminal answers a query for
them, otherwise Sixel if the terminal reports it (attribute 4 of its device
attributes), otherwise 24-bit color. The terminal is asked together with the
cell height (one round trip, which its reply to the device attributes ends),
and only if the output is a terminal; the answer is kept for the frames of an
animation. The environment variable `LIBXS_TERM` selects the mode at runtime
(`rgb24`, `rgb256`, `ascii`, `sixel`, `auto`, `kitty`, or the number of the
mode) and overrides `info->mode`, except a request for plain characters. If
Sixel or kitty graphics are selected this way or by `LIBXS_TERM_AUTO`, the
caller's `info->columns` (character cells) are ignored and the image is shown
at full resolution.

From Fortran (`USE libxs`), the generic `libxs_term_write` prints to stdout. It
takes a contiguous array of `REAL(8)`, `REAL(4)`, `INTEGER(4)`, or `INTEGER(8)`
and the two extents (width first), and optionally the channels, columns, rows
to rewind, mode, and range (two `REAL(8)`).

```Fortran
rows = libxs_term_write(values, [nx, ny], columns=60, mode=LIBXS_TERM_ASCII)
```
