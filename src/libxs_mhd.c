/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxs/libxs_mhd.h>
#include <libxs/libxs_mem.h>
#include <libxs/libxs_sync.h>
#include <libxs/libxs_str.h>
#include "libxs_crc32.h"

#if !defined(_WIN32)
# include <termios.h>
# include <unistd.h>
# include <fcntl.h>
# include <poll.h>
#endif

#if !defined(LIBXS_MHD_MAX_LINELENGTH)
# define LIBXS_MHD_MAX_LINELENGTH 1024
#endif

#if !defined(LIBXS_MHD_MAX_STRLENGTH)
# define LIBXS_MHD_MAX_STRLENGTH FILENAME_MAX
#endif

#if !defined(LIBXS_MHD_MAX_ELEMSIZE)
# define LIBXS_MHD_MAX_ELEMSIZE 8
#endif

#define LIBXS_MHD_MINMAX(TYPE, DATA, NELEMENTS, PMIN_INOUT, PMAX_INOUT) do { \
  LIBXS_ASSERT(NULL != (PMIN_INOUT) && NULL != (PMAX_INOUT)); \
  if (0 < (NELEMENTS)) { \
    size_t libxs_mhd_minmax_index_ = 0; \
    do { \
      TYPE libxs_mhd_minmax_value_; \
      LIBXS_ASSERT(NULL != (DATA)); \
      libxs_mhd_minmax_value_ = ((const TYPE*)DATA)[libxs_mhd_minmax_index_]; \
      if (libxs_mhd_minmax_value_ < *((const TYPE*)PMIN_INOUT)) { \
        *((TYPE*)PMIN_INOUT) = libxs_mhd_minmax_value_; \
      } \
      else if (libxs_mhd_minmax_value_ > *((const TYPE*)PMAX_INOUT)) { \
        *((TYPE*)PMAX_INOUT) = libxs_mhd_minmax_value_; \
      } \
      ++libxs_mhd_minmax_index_; \
    } while (libxs_mhd_minmax_index_ < (NELEMENTS)); \
  } \
  else *((TYPE*)PMIN_INOUT) = *((TYPE*)PMAX_INOUT) = 0; \
} while(0)

/**
 * Unified element-conversion macro parameterized by IS_FLOAT (compile-time constant).
 * IS_FLOAT=1: float/double source - NaN guard, no intermediate rounding.
 * IS_FLOAT=0: integer source - no NaN, rounds intermediate scaled value.
 */
#define LIBXS_MHD_ELEMENT_CONVERSION_IMPL(SRC_TYPE, IS_FLOAT, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT) do { \
  const libxs_data_t mhd_dst_ = (NULL == (DST_INFO) ? (SRC_ENUM) : (DST_INFO)->type); \
  /* mhd_h_ = 0.5 for integer DST_TYPE (nearest-integer rounding), 0.0 for float DST_TYPE */ \
  const double mhd_h_ = (0.5 - (DST_TYPE)0.5); \
  SRC_TYPE mhd_s_ = *((const SRC_TYPE*)PSRC); \
  double mhd_s0_ = 0, mhd_s1_ = 0; \
  if (NULL != (PSRC_MIN) && (!(IS_FLOAT) || LIBXS_NOTNAN(mhd_s_))) { \
    assert(NULL != (PSRC_MAX)); \
    mhd_s0_ = (double)*((const SRC_TYPE*)PSRC_MIN); mhd_s1_ = (double)*((const SRC_TYPE*)PSRC_MAX); \
    assert(mhd_s0_ <= mhd_s1_); \
  } \
  if (LIBXS_TYPEORDER(LIBXS_DATATYPE_I64) <= LIBXS_TYPEORDER(mhd_dst_) && mhd_s0_ < mhd_s1_) { /* scale (integer-type) */ \
    /* an unsigned destination spans the whole range, a signed one keeps zero in place */ \
    const int mhd_u_ = (0 != LIBXS_ENUM_IS_UINT(mhd_dst_)); \
    if (0 == mhd_u_ && 0 == LIBXS_ENUM_PROMOTE(mhd_dst_, SRC_ENUM) && 0 > mhd_s0_ && 0 < mhd_s1_) { \
      mhd_s1_ = LIBXS_MAX(-mhd_s0_, mhd_s1_); mhd_s0_ = -mhd_s1_; \
    } \
    { const double mhd_d0_ = ((0 != mhd_u_ || 0 <= mhd_s0_) ? 0 : (DST_MIN)); \
      const double mhd_d1_ = ((0 != mhd_u_ || 0 <= mhd_s1_) ? (DST_MAX) : 0); \
      const double mhd_d_ = ((double)mhd_s_ - mhd_s0_) \
        * (mhd_d1_ - mhd_d0_) / (mhd_s1_ - mhd_s0_) + mhd_d0_; \
      *((DST_TYPE*)PDST) = (DST_TYPE)LIBXS_CLMP(0 <= mhd_d_ ? (mhd_d_ + mhd_h_) : (mhd_d_ - mhd_h_), mhd_d0_, mhd_d1_); \
    } \
  } \
  else if (LIBXS_ENUM_IS_UINT(mhd_dst_) && NULL != (DST_INFO) \
    && LIBXS_MHD_ELEMENT_CONVERSION_MODULUS == (DST_INFO)->hint) \
  { /* hint */ \
    const double mhd_d_ = (DST_MAX) - (DST_MIN) + 1, mhd_q_ = mhd_s_ / mhd_d_; \
    *((DST_TYPE*)PDST) = (DST_TYPE)(mhd_s_ - mhd_d_ * (DST_TYPE)mhd_q_); \
  } \
  else if (0 == LIBXS_ENUM_PROMOTE(mhd_dst_, SRC_ENUM)) { /* clamp */ \
    if (IS_FLOAT) { /* float source: round towards zero before clamping */ \
      *((DST_TYPE*)PDST) = (DST_TYPE)(0 <= (double)(mhd_s_) ? LIBXS_CLMP(mhd_s_ + mhd_h_, DST_MIN, DST_MAX) : LIBXS_CLMP(mhd_s_ - mhd_h_, DST_MIN, DST_MAX)); \
    } \
    else { \
      *((DST_TYPE*)PDST) = (DST_TYPE)LIBXS_CLMP(mhd_s_, DST_MIN, DST_MAX); \
    } \
  } \
  else { /* promote */ \
    if (IS_FLOAT) { \
      *((DST_TYPE*)PDST) = (DST_TYPE)(0 <= (double)(mhd_s_) ? (mhd_s_ + mhd_h_) : (mhd_s_ - mhd_h_)); \
    } \
    else { \
      *((DST_TYPE*)PDST) = (DST_TYPE)mhd_s_; \
    } \
  } \
  RESULT = EXIT_SUCCESS; \
} while(0)

#define LIBXS_MHD_ELEMENT_CONVERSION_F(SRC_TYPE, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT) \
  LIBXS_MHD_ELEMENT_CONVERSION_IMPL(SRC_TYPE, 1, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT)
#define LIBXS_MHD_ELEMENT_CONVERSION_I(SRC_TYPE, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT) \
  LIBXS_MHD_ELEMENT_CONVERSION_IMPL(SRC_TYPE, 0, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT)
#define LIBXS_MHD_ELEMENT_CONVERSION_U LIBXS_MHD_ELEMENT_CONVERSION_I

#define LIBXS_MHD_ELEMENT_CONVERSION(DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT) do { \
  LIBXS_ASSERT_MSG(NULL != (PDST) && NULL != (PSRC), "Invalid input or output"); \
  switch((int)(SRC_ENUM)) { \
    case LIBXS_DATATYPE_I64: { \
      LIBXS_MHD_ELEMENT_CONVERSION_I(long long, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT); \
    } break; \
    case LIBXS_DATATYPE_I32: { \
      LIBXS_MHD_ELEMENT_CONVERSION_I(int, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT); \
    } break; \
    case LIBXS_DATATYPE_I16: { \
      LIBXS_MHD_ELEMENT_CONVERSION_I(short, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT); \
    } break; \
    case LIBXS_DATATYPE_I8: { \
      LIBXS_MHD_ELEMENT_CONVERSION_I(signed char, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT); \
    } break; \
    case LIBXS_DATATYPE_U64: { \
      LIBXS_MHD_ELEMENT_CONVERSION_U(unsigned long long, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT); \
    } break; \
    case LIBXS_DATATYPE_U32: { \
      LIBXS_MHD_ELEMENT_CONVERSION_U(unsigned int, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT); \
    } break; \
    case LIBXS_DATATYPE_U16: { \
      LIBXS_MHD_ELEMENT_CONVERSION_U(unsigned short, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT); \
    } break; \
    case LIBXS_DATATYPE_U8: { \
      LIBXS_MHD_ELEMENT_CONVERSION_U(unsigned char, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT); \
    } break; \
    case LIBXS_DATATYPE_F64: { \
      LIBXS_MHD_ELEMENT_CONVERSION_F(double, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT); \
    } break; \
    case LIBXS_DATATYPE_F32: { \
      LIBXS_MHD_ELEMENT_CONVERSION_F(float, DST_TYPE, DST_INFO, DST_MIN, DST_MAX, PDST, SRC_ENUM, PSRC, PSRC_MIN, PSRC_MAX, RESULT); \
    } break; \
    default: RESULT = EXIT_FAILURE; \
  } \
} while(0)


LIBXS_API const char* libxs_mhd_typename(libxs_data_t type, const char** ctypename)
{
  const char *mhd_typename = NULL, *c_typename = NULL;
  switch ((int)type) {
    case LIBXS_DATATYPE_F64:  { mhd_typename = "MET_DOUBLE";  c_typename = "double";             } break;
    case LIBXS_DATATYPE_F32:  { mhd_typename = "MET_FLOAT";   c_typename = "float";              } break;
    case LIBXS_DATATYPE_I64:  { mhd_typename = "MET_LONG";    c_typename = "signed long long";   } break;
    case LIBXS_DATATYPE_I32:  { mhd_typename = "MET_INT";     c_typename = "signed int";         } break;
    case LIBXS_DATATYPE_I16:  { mhd_typename = "MET_SHORT";   c_typename = "signed short";       } break;
    case LIBXS_DATATYPE_I8:   { mhd_typename = "MET_CHAR";    c_typename = "signed char";        } break;
    case LIBXS_DATATYPE_U64:  { mhd_typename = "MET_ULONG";   c_typename = "unsigned long long"; } break;
    case LIBXS_DATATYPE_U32:  { mhd_typename = "MET_UINT";    c_typename = "unsigned int";       } break;
    case LIBXS_DATATYPE_U16:  { mhd_typename = "MET_USHORT";  c_typename = "unsigned short";     } break;
    case LIBXS_DATATYPE_U8:   { mhd_typename = "MET_UCHAR";   c_typename = "unsigned char";      } break;
    default: LIBXS_ASSERT_MSG(0, "Unknown type"); /* fallback */
  }
  if (NULL != ctypename) *ctypename = c_typename;
  return mhd_typename;
}


LIBXS_API libxs_data_t libxs_mhd_typeinfo(const char elemname[])
{
  libxs_data_t result = LIBXS_DATATYPE_UNKNOWN;
  if (0 == strcmp("MET_DOUBLE", elemname)) {
    result = LIBXS_DATATYPE_F64;
  }
  else if (0 == strcmp("MET_FLOAT", elemname)) {
    result = LIBXS_DATATYPE_F32;
  }
  else if (0 == strcmp("MET_LONG", elemname)) {
    result = LIBXS_DATATYPE_I64;
  }
  else if (0 == strcmp("MET_INT", elemname)) {
    result = LIBXS_DATATYPE_I32;
  }
  else if (0 == strcmp("MET_SHORT", elemname)) {
    result = LIBXS_DATATYPE_I16;
  }
  else if (0 == strcmp("MET_CHAR", elemname)) {
    result = LIBXS_DATATYPE_I8;
  }
  else if (0 == strcmp("MET_ULONG", elemname)) {
    result = LIBXS_DATATYPE_U64;
  }
  else if (0 == strcmp("MET_UINT", elemname)) {
    result = LIBXS_DATATYPE_U32;
  }
  else if (0 == strcmp("MET_USHORT", elemname)) {
    result = LIBXS_DATATYPE_U16;
  }
  else if (0 == strcmp("MET_UCHAR", elemname)) {
    result = LIBXS_DATATYPE_U8;
  }
  return result;
}


LIBXS_API_INLINE int internal_libxs_mhd_readline(char buffer[], char split, size_t* key_end, size_t* value_begin)
{
  int result = EXIT_SUCCESS;
  char *const isplit = strchr(buffer, split);

  if (NULL != isplit) {
    char* i = isplit;
    LIBXS_ASSERT(NULL != key_end && NULL != value_begin);
    while (buffer != i) { --i;  if (0 == isspace((int)(*i))) break; }
    *key_end = i - buffer + 1;
    i = isplit;
    while ('\n' != *++i) if (0 == isspace((int)(*i))) break;
    *value_begin = i - buffer;
    while (0 != *i && 0 != isprint((int)(*i))) ++i;
    if (0 == isprint((int)(*i))) *i = 0; /* fix-up */
    if (i <= (buffer + *value_begin)) result = EXIT_FAILURE;
  }
  else {
    result = EXIT_FAILURE;
  }
  return result;
}


LIBXS_API int libxs_mhd_read_header(const char header_filename[], size_t filename_max_length,
  char filename[], libxs_mhd_info_t* info, size_t size[],
  char extension[], size_t* extension_size)
{
  const size_t extension_capacity = (NULL != extension && NULL != extension_size) ? *extension_size : 0;
  int result = EXIT_SUCCESS;
  char buffer[LIBXS_MHD_MAX_LINELENGTH];
  FILE *const file = (
      0 < filename_max_length && NULL != filename &&
      NULL != info && 0 < info->ndims && NULL != size)
    ? fopen(header_filename, "rb") : NULL;
  if (NULL != file) {
    size_t key_end, value_begin;
    if (NULL != extension_size) *extension_size = 0;
    info->header_size = 0;
    memset(size, 0, info->ndims * sizeof(*size));
    info->type = LIBXS_DATATYPE_UNKNOWN;
    info->ncomponents = 1;
    if (header_filename != filename) {
      *filename = 0;
    }
    while (0 != fgets(buffer, sizeof(buffer), file) && EXIT_SUCCESS == result &&
      EXIT_SUCCESS == internal_libxs_mhd_readline(buffer, '=', &key_end, &value_begin))
    {
      if (0 == strncmp("NDims", buffer, key_end)
        && key_end == strlen("NDims"))
      {
        const int value = atoi(buffer + value_begin);
        if (0 < value && value <= ((int)info->ndims)) {
          info->ndims = value;
        }
      }
      else if (0 == strncmp("ElementNumberOfChannels", buffer, key_end)
        && key_end == strlen("ElementNumberOfChannels"))
      {
        const int value = atoi(buffer + value_begin);
        if (0 < value) info->ncomponents = value;
        else result = EXIT_FAILURE;
      }
      else if (NULL != extension_size
        && 0 == strncmp("ExtensionDataSize", buffer, key_end)
        && key_end == strlen("ExtensionDataSize"))
      {
        const int value = atoi(buffer + value_begin);
        if (0 <= value) *extension_size = value;
        else result = EXIT_FAILURE;
      }
      else if (0 == strncmp("ElementType", buffer, key_end)
        && key_end == strlen("ElementType"))
      {
        const libxs_data_t value = libxs_mhd_typeinfo(buffer + value_begin);
        if (LIBXS_DATATYPE_UNKNOWN != value) {
          info->type = value;
        }
      }
      else if (0 == strncmp("ElementDataFile", buffer, key_end)
        && key_end == strlen("ElementDataFile"))
      {
        const char *const value = buffer + value_begin;
        if (0 == strcmp("LOCAL", value) || 0 == strcmp(header_filename, value)) {
          const long file_position = ftell(file); /* determine the header size */
          const size_t len = strlen(header_filename);
          if (0 <= file_position && len <= filename_max_length) {
            memcpy(filename, header_filename, len + 1);
            LIBXS_ASSERT(0 == filename[len]);
            info->header_size = ftell(file);
          }
          else {
            result = EXIT_FAILURE;
          }
          break; /* ElementDataFile is just before the raw data */
        }
        else {
          const size_t len = strlen(value);
          if (len <= filename_max_length) {
            memcpy(filename, value, len + 1);
            LIBXS_ASSERT(0 == filename[len]);
          }
          else result = EXIT_FAILURE;
        }
      }
      else if (0 == strncmp("DimSize", buffer, key_end)
        && key_end == strlen("DimSize"))
      {
        char* value = buffer + value_begin;
        size_t *isize = size, n = 0;
        while (EXIT_SUCCESS == internal_libxs_mhd_readline(
            value, ' ', &key_end, &value_begin)
          && n < info->ndims)
        {
          const int ivalue = atoi(value);
          if (0 < ivalue) {
            *isize = ivalue;
          }
          else {
            result = EXIT_FAILURE;
          }
          value += key_end + 1;
          ++isize;
          ++n;
        }
        if (EXIT_SUCCESS == result) {
          if (0 != *value && n < info->ndims) {
            const int ivalue = atoi(value);
            if (0 < ivalue) {
              *isize = ivalue;
            }
            else {
              result = EXIT_FAILURE;
            }
            ++n;
          }
        }
      }
      else if (0 == strncmp("BinaryData", buffer, key_end)
        && key_end == strlen("BinaryData"))
      {
        const char *const value = buffer + value_begin;
        if (0 != strcmp("True", value)) result = EXIT_FAILURE;
      }
      else if (0 == strncmp("CompressedData", buffer, key_end)
        && key_end == strlen("CompressedData"))
      {
        const char *const value = buffer + value_begin;
        if (0 != strcmp("False", value)) result = EXIT_FAILURE;
      }
      else if ((0 == strncmp("BinaryDataByteOrderMSB", buffer, key_end) && key_end == strlen("BinaryDataByteOrderMSB"))
            || (0 == strncmp("ElementByteOrderMSB",    buffer, key_end) && key_end == strlen("ElementByteOrderMSB")))
      {
        const char *const value = buffer + value_begin;
        if (0 != strcmp("False", value)) result = EXIT_FAILURE;
      }
    }
    if (EXIT_SUCCESS == result &&
       (0 == *filename || 0 == LIBXS_TYPESIZE(info->type)))
    {
      result = EXIT_FAILURE;
    }
    /* check size (zero extent in any dimension is invalid) */
    if (EXIT_SUCCESS == result) {
      size_t i;
      for (i = 0; i < info->ndims; ++i) {
        if (0 == size[i]) {
          result = EXIT_FAILURE;
          break;
        }
      }
    }
    /* prefix the path of the header file to make sure that the data file can be found */
    if (EXIT_SUCCESS == result && 0 == info->header_size) {
      const char* split = header_filename + strlen(header_filename) - 1;
      while (header_filename != split && NULL == strchr("/\\", *split)) --split;
      if (header_filename < split) {
        const size_t len = strlen(filename), n = split - header_filename + 1;
        if ((len + n) <= filename_max_length) {
          size_t i;
          for (i = 1; i <= len; ++i) filename[len + n - i] = filename[len - i];
          for (i = 0; i < n; ++i) filename[i] = header_filename[i];
          filename[len + n] = '\0';
        }
      }
    }
    /* read extension data if requested */
    if (EXIT_SUCCESS == result && NULL != extension
      && NULL != extension_size && 0 < *extension_size)
    {
      const size_t readsize = (*extension_size <= extension_capacity) ? *extension_size : extension_capacity;
      if (0 != info->header_size) { /* LOCAL: seek from end of file */
        if (0 != fseek(file, -(long)*extension_size, SEEK_END)
          || readsize != fread(extension, 1, readsize, file))
        {
          result = EXIT_FAILURE;
        }
      }
      else { /* external data file */
        FILE *const data_file = fopen(filename, "rb");
        if (NULL != data_file) {
          if (0 != fseek(data_file, -(long)*extension_size, SEEK_END)
            || readsize != fread(extension, 1, readsize, data_file))
          {
            result = EXIT_FAILURE;
          }
          fclose(data_file);
        }
        else result = EXIT_FAILURE;
      }
    }
    /* release file handle */
    if (0 != fclose(file) && EXIT_SUCCESS == result) result = EXIT_FAILURE;
  }
  else {
    result = EXIT_FAILURE;
  }
  return result;
}


LIBXS_API int libxs_mhd_element_conversion(void* dst, const libxs_mhd_element_handler_info_t* dst_info,
  libxs_data_t src_type, const void* src, const void* src_min, const void* src_max,
  size_t index, void* context)
{
  const libxs_data_t dst_type = (NULL == dst_info ? src_type : dst_info->type);
  int result = EXIT_SUCCESS;
  LIBXS_UNUSED(index); LIBXS_UNUSED(context);
  switch ((int)dst_type) {
    case LIBXS_DATATYPE_F64: {
      LIBXS_MHD_ELEMENT_CONVERSION(double, dst_info, -1.0, 1.0, dst, src_type, src, src_min, src_max, result);
    } break;
    case LIBXS_DATATYPE_F32: {
      LIBXS_MHD_ELEMENT_CONVERSION(float, dst_info, -1.0, 1.0, dst, src_type, src, src_min, src_max, result);
    } break;
    case LIBXS_DATATYPE_I64: {
      LIBXS_MHD_ELEMENT_CONVERSION(long long, dst_info, -9223372036854775808.0, 9223372036854775807.0, dst, src_type, src, src_min, src_max, result);
    } break;
    case LIBXS_DATATYPE_I32: {
      LIBXS_MHD_ELEMENT_CONVERSION(int, dst_info, -2147483648.0, 2147483647.0, dst, src_type, src, src_min, src_max, result);
    } break;
    case LIBXS_DATATYPE_I16: {
      LIBXS_MHD_ELEMENT_CONVERSION(short, dst_info, -32768.0, 32767.0, dst, src_type, src, src_min, src_max, result);
    } break;
    case LIBXS_DATATYPE_I8: {
      LIBXS_MHD_ELEMENT_CONVERSION(signed char, dst_info, -128.0, 127.0, dst, src_type, src, src_min, src_max, result);
    } break;
    case LIBXS_DATATYPE_U64: {
      LIBXS_MHD_ELEMENT_CONVERSION(unsigned long long, dst_info, 0.0, 18446744073709551615.0, dst, src_type, src, src_min, src_max, result);
    } break;
    case LIBXS_DATATYPE_U32: {
      LIBXS_MHD_ELEMENT_CONVERSION(unsigned int, dst_info, 0.0, 4294967295.0, dst, src_type, src, src_min, src_max, result);
    } break;
    case LIBXS_DATATYPE_U16: {
      LIBXS_MHD_ELEMENT_CONVERSION(unsigned short, dst_info, 0.0, 65535.0, dst, src_type, src, src_min, src_max, result);
    } break;
    case LIBXS_DATATYPE_U8: {
      LIBXS_MHD_ELEMENT_CONVERSION(unsigned char, dst_info, 0.0, 255.0, dst, src_type, src, src_min, src_max, result);
    } break;
    default: result = EXIT_FAILURE;
  }
  return result;
}


LIBXS_API int libxs_mhd_element_comparison(void* dst, const libxs_mhd_element_handler_info_t* dst_info,
  libxs_data_t src_type, const void* src, const void* src_min, const void* src_max,
  size_t index, void* context)
{
  const size_t typesize = LIBXS_TYPESIZE(src_type);
  int result;
  LIBXS_UNUSED(index); LIBXS_UNUSED(context);
  if (NULL == dst_info || dst_info->type == src_type) { /* direct comparison */
    result = libxs_diff(src, dst, (unsigned char)typesize);
  }
  else { /* conversion into destination type */
    /* libxs_diff loads in 16-Byte chunks, hence vector-width scratch */
    char element[LIBXS_MAX(LIBXS_MHD_MAX_ELEMSIZE, 16)];
    result = libxs_mhd_element_conversion(element, dst_info,
      src_type, src, src_min, src_max, 0, NULL);
    if (EXIT_SUCCESS == result) {
      result = libxs_diff(dst, element, (unsigned char)LIBXS_TYPESIZE(dst_info->type));
    }
  }
  return result;
}


/* coverity[var_deref_op] */
LIBXS_API_INLINE int internal_libxs_mhd_minmax(const void* data, size_t nelements,
  libxs_data_t type, void* minval, void* maxval)
{
  int result;
  if ((NULL != data || 0 == nelements) && NULL != minval && NULL != maxval) {
    result = EXIT_SUCCESS;
    switch ((int)type) {
      case LIBXS_DATATYPE_F64: {
        LIBXS_MHD_MINMAX(double, data, nelements, minval, maxval);              } break;
      case LIBXS_DATATYPE_F32: {
        LIBXS_MHD_MINMAX(float, data, nelements, minval, maxval);               } break;
      case LIBXS_DATATYPE_I64: {
        LIBXS_MHD_MINMAX(long long, data, nelements, minval, maxval);           } break;
      case LIBXS_DATATYPE_I32: {
        LIBXS_MHD_MINMAX(int, data, nelements, minval, maxval);                 } break;
      case LIBXS_DATATYPE_I16: {
        LIBXS_MHD_MINMAX(short, data, nelements, minval, maxval);               } break;
      case LIBXS_DATATYPE_I8: {
        LIBXS_MHD_MINMAX(signed char, data, nelements, minval, maxval);         } break;
      case LIBXS_DATATYPE_U64: {
        LIBXS_MHD_MINMAX(unsigned long long, data, nelements, minval, maxval);  } break;
      case LIBXS_DATATYPE_U32: {
        LIBXS_MHD_MINMAX(unsigned int, data, nelements, minval, maxval);        } break;
      case LIBXS_DATATYPE_U16: {
        LIBXS_MHD_MINMAX(unsigned short, data, nelements, minval, maxval);      } break;
      case LIBXS_DATATYPE_U8: {
        LIBXS_MHD_MINMAX(unsigned char, data, nelements, minval, maxval);       } break;
      default: result = EXIT_FAILURE;
    }
  }
  else {
    result = EXIT_FAILURE;
  }
  return result;
}


#define LIBXS_MHD_RANGE(TYPE, TMIN, TMAX) do { \
  *(TYPE*)minval = (TYPE)LIBXS_CLMP(write_info->range[0], TMIN, TMAX); \
  *(TYPE*)maxval = (TYPE)LIBXS_CLMP(write_info->range[1], TMIN, TMAX); \
} while (0)
/**
 * The value range a caller fixed (libxs_mhd_write_info_t::range) as two elements of
 * the given type. The bounds are cast, clamped to what the type holds, rather than
 * converted: the element conversion clamps a floating-point value to [-1, 1].
 * EXIT_FAILURE where no range is fixed.
 */
LIBXS_API_INLINE int internal_libxs_mhd_range(const libxs_mhd_write_info_t* write_info,
  libxs_data_t type, void* minval, void* maxval)
{
  int result = EXIT_FAILURE;
  if (NULL != write_info && write_info->range[0] < write_info->range[1]) {
    result = EXIT_SUCCESS;
    switch ((int)type) {
      case LIBXS_DATATYPE_F64: LIBXS_MHD_RANGE(double, -DBL_MAX, DBL_MAX); break;
      case LIBXS_DATATYPE_F32: LIBXS_MHD_RANGE(float, -FLT_MAX, FLT_MAX); break;
      case LIBXS_DATATYPE_I64: LIBXS_MHD_RANGE(long long,
        -9223372036854775808.0, 9223372036854775807.0); break;
      case LIBXS_DATATYPE_I32: LIBXS_MHD_RANGE(int, -2147483648.0, 2147483647.0); break;
      case LIBXS_DATATYPE_I16: LIBXS_MHD_RANGE(short, -32768.0, 32767.0); break;
      case LIBXS_DATATYPE_I8: LIBXS_MHD_RANGE(signed char, -128.0, 127.0); break;
      case LIBXS_DATATYPE_U64: LIBXS_MHD_RANGE(unsigned long long,
        0.0, 18446744073709551615.0); break;
      case LIBXS_DATATYPE_U32: LIBXS_MHD_RANGE(unsigned int, 0.0, 4294967295.0); break;
      case LIBXS_DATATYPE_U16: LIBXS_MHD_RANGE(unsigned short, 0.0, 65535.0); break;
      case LIBXS_DATATYPE_U8: LIBXS_MHD_RANGE(unsigned char, 0.0, 255.0); break;
      default: result = EXIT_FAILURE;
    }
  }
  return result;
}
#undef LIBXS_MHD_RANGE


LIBXS_API_INTERN int internal_libxs_mhd_read(FILE* /*file*/, void* /*data*/, const size_t /*size*/[], const size_t /*pitch*/[],
  size_t /*ndims*/, size_t /*ncomponents*/, libxs_data_t /*type_stored*/, size_t /*typesize*/,
  const libxs_mhd_element_handler_info_t* /*handler_info*/, libxs_mhd_element_handler_t /*handler*/,
  void* /*handler_context*/, size_t /*index_base*/,
  void* /*minval*/, void* /*maxval*/, int /*minmax*/);
LIBXS_API_INTERN int internal_libxs_mhd_read(FILE* file, void* data, const size_t size[], const size_t pitch[],
  size_t ndims, size_t ncomponents, libxs_data_t type_stored, size_t typesize,
  const libxs_mhd_element_handler_info_t* handler_info, libxs_mhd_element_handler_t handler,
  void* handler_context, size_t index_base, void* minval, void* maxval, int minmax)
{
  const size_t typesize_stored = LIBXS_TYPESIZE(type_stored);
  int result = EXIT_SUCCESS;
  LIBXS_ASSERT(NULL != pitch && 0 != typesize);
  if (1 < ndims) {
    if (size[0] <= pitch[0]) {
      const size_t d = ndims - 1;

      if (EXIT_SUCCESS == result) {
        if (size[d] <= pitch[d]) {
          size_t sub_size = ncomponents * typesize * pitch[0], sub_count = ncomponents * size[0], i;

          for (i = 1; i < d; ++i) {
            if (size[i] <= pitch[i]) {
              sub_size *= pitch[i];
              sub_count *= size[i];
            }
            else {
              result = EXIT_FAILURE;
              break;
            }
          }
          for (i = 0; i < size[d] && EXIT_SUCCESS == result; ++i) {
            result = internal_libxs_mhd_read(file, data, size, pitch, d, ncomponents,
              type_stored, typesize, handler_info, handler, handler_context,
              index_base + i * sub_count, minval, maxval, minmax);
            data = ((char*)data) + sub_size;
          }
        }
        else result = EXIT_FAILURE;
      }
    }
    else result = EXIT_FAILURE;
  }
  else if (1 == ndims) {
    if (size[0] <= pitch[0]) {
      if ((NULL == handler_info || type_stored == handler_info->type) && NULL == handler) { /* fast-path */
        if (size[0] != fread(data, ncomponents * typesize_stored, size[0], file)) result = EXIT_FAILURE;
      }
      else { /* data-conversion or custom data-handler */
        const libxs_mhd_element_handler_t handle_element = (0 == minmax
          ? (NULL != handler ? handler : libxs_mhd_element_conversion)
          : (NULL));
        char element[LIBXS_MHD_MAX_ELEMSIZE];
        size_t i, j;
        for (i = 0; i < size[0]; ++i) {
          for (j = 0; j < ncomponents; ++j) {
            if (EXIT_SUCCESS == result) {
              if (1 == fread(element, typesize_stored, 1, file)) {
                if (NULL == handle_element) { /* determine value-range for scaled data-conversion */
                  LIBXS_ASSERT(0 != minmax);
                  result = internal_libxs_mhd_minmax(element, 1/*n*/, type_stored, minval, maxval);
                }
                else { /* re-read data incl. conversion */
                  LIBXS_ASSERT(0 == minmax);
                  result = handle_element(data, handler_info, type_stored, element, minval, maxval,
                    index_base + i * ncomponents + j, handler_context);
                  data = ((char*)data) + typesize;
                }
              }
              else result = EXIT_FAILURE;
            }
            else {
              i = size[0]; /* break outer */
              break;
            }
          }
        }
      }
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


LIBXS_API int libxs_mhd_read(const char filename[], const size_t offset[], const size_t size[], const size_t pitch[],
  const libxs_mhd_info_t* info, void* data, const libxs_mhd_element_handler_info_t* handler_info,
  libxs_mhd_element_handler_t handler, void* handler_context)
{
  int result = EXIT_SUCCESS;
  const size_t ndims = (NULL != info ? info->ndims : 0);
  const size_t ncomponents = (NULL != info ? info->ncomponents : 0);
  const size_t header_size = (NULL != info ? info->header_size : 0);
  const libxs_data_t type_stored = (NULL != info ? info->type : LIBXS_DATATYPE_UNKNOWN);
  const libxs_data_t datatype = (NULL == handler_info ? type_stored : handler_info->type);
  FILE *const file = ((NULL != filename && 0 != *filename && NULL != data &&
      NULL != size && 0 != ndims && 0 != ncomponents &&
      0 != LIBXS_TYPESIZE(type_stored) && /* UNKNOWN or zero-initialized */
      0 != LIBXS_TYPESIZE(datatype))
    ? fopen(filename, "rb")
    : NULL);
  if (NULL != file) {
    size_t pitch1 = 0, size1 = 0;
    const size_t *const shape = (NULL != pitch ? pitch : size);
    const size_t offset1 = libxs_offset(ndims, offset, shape, &pitch1);
    const size_t typesize = LIBXS_TYPESIZE(datatype);
    size_t i;
    LIBXS_EXPECT(0 == libxs_offset(ndims, NULL, size, &size1));
    result = ((offset1 + size1) <= pitch1 ? EXIT_SUCCESS : EXIT_FAILURE);
    /* check that size is less-equal than pitch */
    if (EXIT_SUCCESS == result) {
      for (i = 0; i < ndims; ++i) if (size[i] > shape[i]) {
        result = EXIT_FAILURE;
        break;
      }
    }
    /* zeroing buffer if pitch is larger than size */
    if (EXIT_SUCCESS == result && size1 != pitch1 && NULL == handler) {
      memset(data, 0, pitch1 * ncomponents * typesize);
    }
    if (EXIT_SUCCESS == result) {
      char *const output = ((char*)data) + offset1 * ncomponents * typesize;
      char minmax[2*(LIBXS_MHD_MAX_ELEMSIZE)];
      if (0 != header_size) result = fseek(file, (long)header_size, SEEK_SET); /* set position to data section */
      if (EXIT_SUCCESS == result && (NULL != handler /* slow-path */
        || (datatype != type_stored && LIBXS_MHD_ELEMENT_CONVERSION_DEFAULT == handler_info->hint)))
      { /* conversion needed */
        const size_t typesize_stored = LIBXS_TYPESIZE(type_stored);
        if (1 == fread(minmax, typesize_stored, 1, file)) {
          LIBXS_ASSERT(typesize_stored <= (LIBXS_MHD_MAX_ELEMSIZE));
          LIBXS_MEMCPY(minmax + (LIBXS_MHD_MAX_ELEMSIZE), minmax, typesize_stored);
          result = fseek(file, (long)header_size, SEEK_SET); /* reset file position */
          if (EXIT_SUCCESS == result) {
            result = internal_libxs_mhd_read(file, NULL/*output*/, size, shape,
              ndims, ncomponents, type_stored, typesize, handler_info, handler,
              handler_context, 0, minmax, minmax + (LIBXS_MHD_MAX_ELEMSIZE), 1/*search min-max*/);
          }
          if (EXIT_SUCCESS == result) {
            result = fseek(file, (long)header_size, SEEK_SET); /* reset file position */
          }
        }
        else result = EXIT_FAILURE;
      }
      if (EXIT_SUCCESS == result) {
        result = internal_libxs_mhd_read(file, output, size, shape,
          ndims, ncomponents, type_stored, typesize, handler_info, handler,
          handler_context, 0, minmax, minmax + (LIBXS_MHD_MAX_ELEMSIZE), 0/*use min-max*/);
      }
    }
    /* release file handle */
    if (0 != fclose(file) && EXIT_SUCCESS == result) result = EXIT_FAILURE;
  }
  else {
    result = EXIT_FAILURE;
  }
  return result;
}


LIBXS_API_INTERN int internal_libxs_mhd_write(FILE* /*file*/, const void* /*data*/, const size_t /*size*/[], const size_t /*pitch*/[],
  size_t /*ndims*/, size_t /*ncomponents*/, libxs_data_t /*type_data*/, size_t /*typesize_data*/,
  const libxs_mhd_element_handler_info_t* /*handler_info*/, libxs_mhd_element_handler_t /*handler*/,
  void* /*handler_context*/, size_t /*index_base*/,
  void* /*minval*/, void* /*maxval*/, int /*minmax*/);
LIBXS_API_INTERN int internal_libxs_mhd_write(FILE* file, const void* data, const size_t size[], const size_t pitch[],
  size_t ndims, size_t ncomponents, libxs_data_t type_data, size_t typesize_data,
  const libxs_mhd_element_handler_info_t* handler_info, libxs_mhd_element_handler_t handler,
  void* handler_context, size_t index_base, void* minval, void* maxval, int minmax)
{
  int result = EXIT_SUCCESS;
  LIBXS_ASSERT(NULL != pitch);
  if (1 < ndims) {
    if (size[0] <= pitch[0]) {
      const size_t d = ndims - 1;
      if (EXIT_SUCCESS == result) {
        if (size[d] <= pitch[d]) {
          size_t sub_size = ncomponents * typesize_data * pitch[0], sub_count = ncomponents * size[0], i;

          for (i = 1; i < d; ++i) {
            if (size[i] <= pitch[i]) {
              sub_size *= pitch[i];
              sub_count *= size[i];
            }
            else {
              result = EXIT_FAILURE;
              break;
            }
          }
          for (i = 0; i < size[d] && EXIT_SUCCESS == result; ++i) {
            result = internal_libxs_mhd_write(file, data, size, pitch, d, ncomponents,
              type_data, typesize_data, handler_info, handler, handler_context,
              index_base + i * sub_count, minval, maxval, minmax);
            data = ((const char*)data) + sub_size;
          }
        }
        else result = EXIT_FAILURE;
      }
    }
    else result = EXIT_FAILURE;
  }
  else if (1 == ndims) {
    if (size[0] <= pitch[0]) {
      if ((NULL == handler_info || type_data == handler_info->type) && NULL == handler) { /* fast-path */
        if (size[0] != fwrite(data, ncomponents * typesize_data, size[0], file)) result = EXIT_FAILURE;
      }
      else { /* data-conversion */
        if (0 != minmax) {
          /* determine value-range for scaled data-conversion */
          result = internal_libxs_mhd_minmax(data, size[0] * ncomponents, type_data, minval, maxval);
        }
        else {
          const libxs_mhd_element_handler_t handle_element = (NULL == handler
            ? libxs_mhd_element_conversion : handler);
          char element[LIBXS_MHD_MAX_ELEMSIZE];
          size_t i, j;
          for (i = 0; i < size[0]; ++i) {
            for (j = 0; j < ncomponents; ++j) {
              if (EXIT_SUCCESS == result) {
                const size_t typesize = (NULL == handler_info ? typesize_data
                  : LIBXS_TYPESIZE(handler_info->type));
                result = handle_element(element, handler_info,
                  type_data, data, minval, maxval,
                  index_base + i * ncomponents + j, handler_context);
                if (EXIT_SUCCESS == result) {
                  if (1 == fwrite(element, typesize, 1, file)) {
                    data = ((const char*)data) + typesize_data;
                  }
                  else result = EXIT_FAILURE;
                }
              }
              else {
                i = size[0]; /* break outer */
                break;
              }
            }
          }
        }
      }
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


LIBXS_API_INLINE void internal_libxs_mhd_png_u32be(unsigned char buf[4], uint32_t v)
{
  buf[0] = (unsigned char)(v >> 24); buf[1] = (unsigned char)(v >> 16);
  buf[2] = (unsigned char)(v >> 8);  buf[3] = (unsigned char)v;
}


LIBXS_API_INLINE int internal_libxs_mhd_png_chunk(FILE* file,
  const char type[4], const void* payload, size_t length)
{
  unsigned char head[8];
  int result = EXIT_FAILURE;
  internal_libxs_mhd_png_u32be(head, (uint32_t)length);
  head[4] = (unsigned char)type[0]; head[5] = (unsigned char)type[1];
  head[6] = (unsigned char)type[2]; head[7] = (unsigned char)type[3];
  if (8 == fwrite(head, 1, 8, file)) {
    uint32_t crc = libxs_crc32_iso3309(~(uint32_t)0, head + 4, 4);
    int written = 1;
    if (0 < length) {
      written = (length == fwrite(payload, 1, length, file));
      crc = libxs_crc32_iso3309(crc, payload, length);
    }
    crc = ~crc;
    internal_libxs_mhd_png_u32be(head, crc);
    if (0 != written && 4 == fwrite(head, 1, 4, file)) result = EXIT_SUCCESS;
  }
  return result;
}


LIBXS_API_INTERN int internal_libxs_mhd_write_png(const char filename[],
  const void* data, size_t width, size_t height, size_t pitch_row,
  size_t ncomponents, libxs_data_t type_data,
  const libxs_mhd_write_info_t* write_info, const void* src_minmax)
{
  const libxs_mhd_element_handler_info_t *const handler_info =
    (NULL != write_info ? write_info->handler_info : NULL);
  const libxs_mhd_element_handler_t handler =
    (NULL != write_info ? write_info->handler : NULL);
  void *const handler_context =
    (NULL != write_info ? write_info->handler_context : NULL);
  const libxs_data_t elemtype =
    (NULL != handler_info ? handler_info->type : type_data);
  /* what is scaled to U8: a handler's result, else the data itself */
  const libxs_data_t srctype = (NULL != handler ? elemtype : type_data);
  unsigned char color_type;
  FILE* file = NULL;
  int result = EXIT_SUCCESS;
  const size_t typesize_data = LIBXS_TYPESIZE(type_data);
  const size_t raw_row = ncomponents * width;
  const size_t src_stride = ncomponents * pitch_row * typesize_data;
  const size_t scanline = 1 + raw_row; /* filter byte + pixel data */
  const size_t raw_size = scanline * height;
  /* deflate stored-block framing: 5-byte header per 65535-byte block */
  const size_t nblocks = (raw_size + 65534) / 65535;
  const size_t deflate_size = raw_size + 5 * nblocks;
  const size_t zlib_size = 2 + deflate_size + 4; /* header + deflate + adler32 */
  size_t y, zlib_remain, block_remain;
  uint32_t idat_crc = 0, adler;
  unsigned char buf[16];
  char minmax[2*(LIBXS_MHD_MAX_ELEMSIZE)] = { 0 };
  libxs_mhd_element_handler_info_t png_info;
  const unsigned char* src;
  int ranged = 0;

  switch (ncomponents) {
    case 1: color_type = 0; break; /* grayscale */
    case 3: color_type = 2; break; /* RGB */
    case 4: color_type = 6; break; /* RGBA */
    default: color_type = 0; result = EXIT_FAILURE; break;
  }

  if (EXIT_SUCCESS == result) {
    file = fopen(filename, "wb");
    if (NULL == file) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) { /* PNG signature */
    static const unsigned char sig[8] = {137,80,78,71,13,10,26,10};
    if (8 != fwrite(sig, 1, 8, file)) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) { /* IHDR */
    internal_libxs_mhd_png_u32be(buf + 0, (uint32_t)width);
    internal_libxs_mhd_png_u32be(buf + 4, (uint32_t)height);
    buf[8] = 8; /* bit depth */
    buf[9] = color_type;
    buf[10] = 0; /* compression */
    buf[11] = 0; /* filter */
    buf[12] = 0; /* interlace */
    result = internal_libxs_mhd_png_chunk(file, "IHDR", buf, 13);
  }

  /* min/max for element conversion to U8: fixed by the caller, else given or scanned */
  png_info.type = LIBXS_DATATYPE_U8;
  png_info.hint = LIBXS_MHD_ELEMENT_CONVERSION_DEFAULT;
  if (EXIT_SUCCESS == result) {
    ranged = (EXIT_SUCCESS == internal_libxs_mhd_range(write_info, srctype,
      minmax, minmax + (LIBXS_MHD_MAX_ELEMSIZE))) ? 1 : 0;
  }
  if (EXIT_SUCCESS == result && 0 == ranged && LIBXS_DATATYPE_U8 != srctype) {
    const size_t typesize_elem = LIBXS_TYPESIZE(elemtype);
    if (NULL == handler && NULL != src_minmax) {
      LIBXS_MEMCPY(minmax, src_minmax, typesize_data);
      LIBXS_MEMCPY(minmax + (LIBXS_MHD_MAX_ELEMSIZE),
        (const char*)src_minmax + (LIBXS_MHD_MAX_ELEMSIZE), typesize_data);
    }
    else if (NULL == handler) {
      LIBXS_MEMCPY(minmax, data, typesize_data);
      LIBXS_MEMCPY(minmax + (LIBXS_MHD_MAX_ELEMSIZE), data, typesize_data);
      for (y = 0; y < height && EXIT_SUCCESS == result; ++y) {
        result = internal_libxs_mhd_minmax(
          (const unsigned char*)data + y * src_stride,
          width * ncomponents, type_data,
          minmax, minmax + (LIBXS_MHD_MAX_ELEMSIZE));
      }
    }
    else { /* handler: scan min/max on handler output */
      char first[LIBXS_MHD_MAX_ELEMSIZE];
      result = handler(first, handler_info, type_data, data, NULL, NULL,
        0, handler_context);
      if (EXIT_SUCCESS == result) {
        LIBXS_MEMCPY(minmax, first, typesize_elem);
        LIBXS_MEMCPY(minmax + (LIBXS_MHD_MAX_ELEMSIZE), first, typesize_elem);
        for (y = 0; y < height && EXIT_SUCCESS == result; ++y) {
          size_t c;
          for (c = 0; c < width * ncomponents && EXIT_SUCCESS == result; ++c) {
            const char* elem = (const char*)data + y * src_stride + c * typesize_data;
            char tmp[LIBXS_MHD_MAX_ELEMSIZE];
            result = handler(tmp, handler_info, type_data, elem, NULL, NULL,
              y * raw_row + c, handler_context);
            if (EXIT_SUCCESS == result) {
              result = internal_libxs_mhd_minmax(tmp, 1, elemtype,
                minmax, minmax + (LIBXS_MHD_MAX_ELEMSIZE));
            }
          }
        }
      }
    }
  }

  /* IDAT: manual zlib/deflate stored-block framing */
  if (EXIT_SUCCESS == result) {
    /* IDAT chunk header: length + "IDAT" */
    internal_libxs_mhd_png_u32be(buf, (uint32_t)zlib_size);
    buf[4] = 'I'; buf[5] = 'D'; buf[6] = 'A'; buf[7] = 'T';
    if (8 != fwrite(buf, 1, 8, file)) result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result) {
    idat_crc = libxs_crc32_iso3309(~(uint32_t)0, buf + 4, 4);
    /* zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 (no dict, check bits) */
    buf[0] = 0x78; buf[1] = 0x01;
    if (2 != fwrite(buf, 1, 2, file)) result = EXIT_FAILURE;
    idat_crc = libxs_crc32_iso3309(idat_crc, buf, 2);
  }

  /* write deflate stored blocks containing scanlines */
  src = (const unsigned char*)data;
  adler = 1;
  zlib_remain = raw_size;
  block_remain = 0;
  for (y = 0; y < height && EXIT_SUCCESS == result; ++y) {
    unsigned char filter = 0, pixel;
    size_t x, c;
    /* emit filter byte + row pixels, splitting across stored blocks as needed */
    for (x = 0; x <= raw_row && EXIT_SUCCESS == result; ++x) {
      if (0 == block_remain) {
        /* start a new deflate stored block */
        size_t blen = (zlib_remain <= 65535) ? zlib_remain : 65535;
        buf[0] = (zlib_remain <= 65535) ? 1 : 0; /* BFINAL */
        buf[1] = (unsigned char)(blen & 0xFF);
        buf[2] = (unsigned char)((blen >> 8) & 0xFF);
        buf[3] = (unsigned char)(~blen & 0xFF);
        buf[4] = (unsigned char)((~blen >> 8) & 0xFF);
        if (5 != fwrite(buf, 1, 5, file)) { result = EXIT_FAILURE; break; }
        idat_crc = libxs_crc32_iso3309(idat_crc, buf, 5);
        block_remain = blen;
      }
      if (0 == x) {
        /* filter byte (None=0) */
        if (1 != fwrite(&filter, 1, 1, file)) { result = EXIT_FAILURE; break; }
        idat_crc = libxs_crc32_iso3309(idat_crc, &filter, 1);
        adler = internal_libxs_adler32(adler, &filter, 1);
        --block_remain; --zlib_remain;
      }
      else {
        /* pixel component */
        c = x - 1;
        if (LIBXS_DATATYPE_U8 == type_data && NULL == handler && 0 == ranged) {
          pixel = src[y * src_stride + c];
        }
        else {
          const char* elem = (const char*)src + y * src_stride + c * typesize_data;
          if (NULL != handler) {
            char tmp[LIBXS_MHD_MAX_ELEMSIZE];
            result = handler(tmp, handler_info, type_data, elem, NULL, NULL,
              y * raw_row + c, handler_context);
            if (EXIT_SUCCESS == result) {
              if (LIBXS_DATATYPE_U8 == elemtype && 0 == ranged) {
                pixel = *(unsigned char*)tmp;
              }
              else {
                libxs_mhd_element_conversion(&pixel, &png_info, elemtype, tmp,
                  minmax, minmax + (LIBXS_MHD_MAX_ELEMSIZE),
                  y * raw_row + c, handler_context);
              }
            }
          }
          else {
            libxs_mhd_element_conversion(&pixel, &png_info, type_data, elem,
              minmax, minmax + (LIBXS_MHD_MAX_ELEMSIZE),
              y * raw_row + c, handler_context);
          }
        }
        if (1 != fwrite(&pixel, 1, 1, file)) { result = EXIT_FAILURE; break; }
        idat_crc = libxs_crc32_iso3309(idat_crc, &pixel, 1);
        adler = internal_libxs_adler32(adler, &pixel, 1);
        --block_remain; --zlib_remain;
      }
    }
  }

  /* Adler-32 checksum (big-endian) */
  if (EXIT_SUCCESS == result) {
    internal_libxs_mhd_png_u32be(buf, adler);
    if (4 != fwrite(buf, 1, 4, file)) result = EXIT_FAILURE;
    idat_crc = libxs_crc32_iso3309(idat_crc, buf, 4);
  }
  /* IDAT CRC */
  if (EXIT_SUCCESS == result) {
    idat_crc = ~idat_crc;
    internal_libxs_mhd_png_u32be(buf, idat_crc);
    if (4 != fwrite(buf, 1, 4, file)) result = EXIT_FAILURE;
  }

  /* IEND */
  if (EXIT_SUCCESS == result) {
    result = internal_libxs_mhd_png_chunk(file, "IEND", NULL, 0);
  }

  if (NULL != file && 0 != fclose(file) && EXIT_SUCCESS == result) {
    result = EXIT_FAILURE;
  }
  return result;
}


LIBXS_API int libxs_mhd_write(const char filename[], const size_t offset[], const size_t size[], const size_t pitch[],
  libxs_mhd_info_t* info, const void* data, const libxs_mhd_write_info_t* write_info)
{
  const libxs_mhd_element_handler_info_t *const handler_info = (NULL != write_info ? write_info->handler_info : NULL);
  const libxs_mhd_element_handler_t handler = (NULL != write_info ? write_info->handler : NULL);
  void *const handler_context = (NULL != write_info ? write_info->handler_context : NULL);
  const char *const extension_header = (NULL != write_info ? write_info->extension_header : NULL);
  const void *const extension = (NULL != write_info ? write_info->extension : NULL);
  const size_t extension_size = (NULL != write_info ? write_info->extension_size : 0);
  const size_t ndims = (NULL != info ? info->ndims : 0);
  const size_t ncomponents = (NULL != info ? info->ncomponents : 0);
  const libxs_data_t type_data = (NULL != info ? info->type : LIBXS_DATATYPE_UNKNOWN);
  const libxs_data_t elemtype = (NULL == handler_info ? type_data : handler_info->type);
  const size_t typesize = LIBXS_TYPESIZE(elemtype);
  const char *const elemname = libxs_mhd_typename(elemtype, NULL/*ctypename*/);
  FILE *const file = (NULL != filename && 0 != *filename &&
    NULL != size && 0 != ndims && 0 != ncomponents && NULL != data && NULL != elemname && 0 < typesize)
    ? fopen(filename, "wb")
    : NULL;
  char minmax[2*(LIBXS_MHD_MAX_ELEMSIZE)] = { 0 };
  int minmax_valid = 0;
  int result = EXIT_SUCCESS;
  if (NULL != file) {
    const size_t typesize_data = LIBXS_TYPESIZE(type_data);
    size_t i;
    if (0 < fprintf(file, "NDims = %u\nElementNumberOfChannels = %u\nElementByteOrderMSB = False\nDimSize =",
      (unsigned int)ndims, (unsigned int)ncomponents))
    {
      for (i = 0; i != ndims; ++i) if (0 >= fprintf(file, " %u", (unsigned int)size[i])) {
        result = EXIT_FAILURE;
        break;
      }
    }
    else {
      result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result) {
      if (0 < fprintf(file, "\nElementSpacing =")) {
        for (i = 0; i != ndims; ++i) if (0 >= fprintf(file, " 1.0")) {
          result = EXIT_FAILURE;
          break;
        }
      }
      else result = EXIT_FAILURE;
    }
    if (EXIT_SUCCESS == result && NULL != extension_header && 0 != *extension_header
      && 0 >= fprintf(file, "\n%s", extension_header))
    {
      result = EXIT_FAILURE;
    }
    /* size of the data, which is silently appended after the regular data section */
    if (EXIT_SUCCESS == result && 0 < extension_size
      && 0 >= fprintf(file, "\nExtensionDataSize = %u", (unsigned int)extension_size))
    {
      result = EXIT_FAILURE;
    }
    /* ElementDataFile must be the last entry before writing the data */
    if (EXIT_SUCCESS == result && 0 < fprintf(file,
      "\nElementType = %s\nElementDataFile = LOCAL\n", elemname))
    {
      size_t pitch1 = 0, size1 = 0;
      const size_t* const shape = (NULL != pitch ? pitch : size);
      const size_t offset1 = libxs_offset(ndims, offset, shape, &pitch1);
      const char *const input = ((const char*)data) + offset1 * ncomponents * typesize_data;
      const long file_position = ftell(file); /* determine the header size */
      LIBXS_EXPECT(0 == libxs_offset(ndims, NULL, size, &size1));
      result = ((0 <= file_position && (offset1 + size1) <= pitch1) ? EXIT_SUCCESS : EXIT_FAILURE);
      if (EXIT_SUCCESS == result && (NULL != handler /* slow-path */
        || (type_data != elemtype && LIBXS_MHD_ELEMENT_CONVERSION_DEFAULT == handler_info->hint)))
      { /* conversion needed: a fixed range replaces the search */
        if (EXIT_SUCCESS != internal_libxs_mhd_range(write_info, type_data,
          minmax, minmax + (LIBXS_MHD_MAX_ELEMSIZE)))
        {
          LIBXS_MEMCPY(minmax, data, typesize_data);
          LIBXS_MEMCPY(minmax + (LIBXS_MHD_MAX_ELEMSIZE), data, typesize_data); /* initial condition */
          result = internal_libxs_mhd_write(file, input, size, shape, ndims, ncomponents, type_data, typesize_data,
            handler_info, handler, handler_context, 0,
            minmax, minmax + (LIBXS_MHD_MAX_ELEMSIZE), 1/*search min-max*/);
        }
        if (EXIT_SUCCESS == result) minmax_valid = 1;
      }
      if (EXIT_SUCCESS == result) {
        if (NULL != info) info->header_size = file_position;
        assert(file_position == ftell(file)); /* !LIBXS_ASSERT */
        result = internal_libxs_mhd_write(file, input, size, shape, ndims, ncomponents, type_data, typesize_data,
          handler_info, handler, handler_context, 0,
          minmax, minmax + (LIBXS_MHD_MAX_ELEMSIZE), 0/*use min-max*/);
      }
    }
    /* append the extension data after the regular data section */
    if (EXIT_SUCCESS == result && 0 < extension_size
      && extension_size != fwrite(extension, 1, extension_size, file))
    {
      result = EXIT_FAILURE;
    }
    /* release file handle */
    if (0 != fclose(file) && EXIT_SUCCESS == result) result = EXIT_FAILURE;
  }
  else {
    result = EXIT_FAILURE;
  }
  if (EXIT_SUCCESS == result && 2 == ndims && NULL != getenv("LIBXS_MHD_PNG")) {
    const size_t len = strlen(filename);
    char png_name[LIBXS_MHD_MAX_STRLENGTH];
    if (len < sizeof(png_name) - 4) {
      const size_t *const shape = (NULL != pitch ? pitch : size);
      const size_t typesize_data0 = LIBXS_TYPESIZE(type_data);
      const size_t offset1 = libxs_offset(ndims, offset, shape, NULL);
      const char *const png_data = ((const char*)data) + offset1 * ncomponents * typesize_data0;
      const char *const dot = strrchr(filename, '.');
      const size_t base = (NULL != dot ? (size_t)(dot - filename) : len);
      memcpy(png_name, filename, base);
      memcpy(png_name + base, ".png", 5);
      internal_libxs_mhd_write_png(png_name, png_data,
        size[0], size[1], shape[0], ncomponents, type_data, write_info,
        0 != minmax_valid ? minmax : NULL);
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


LIBXS_API int libxs_png_write(const char filename[], const size_t size[], const size_t pitch[],
  size_t ncomponents, libxs_data_t type, const void* data,
  const libxs_mhd_write_info_t* write_info)
{
  int result = EXIT_FAILURE;
  if (NULL != filename && 0 != *filename && NULL != size && 0 != size[0] && 0 != size[1]
    && NULL != data && 0 != LIBXS_TYPESIZE(type) && (NULL == pitch || size[0] <= pitch[0]))
  {
    result = internal_libxs_mhd_write_png(filename, data, size[0], size[1],
      NULL != pitch ? pitch[0] : size[0], ncomponents, type, write_info, NULL);
  }
  return result;
}


/* An element of the given type as double (0 for an unknown type). */
LIBXS_API_INLINE double internal_libxs_mhd_value(const void* data, libxs_data_t type)
{
  double result;
  switch ((int)type) {
    case LIBXS_DATATYPE_F64: result = *(const double*)data; break;
    case LIBXS_DATATYPE_F32: result = *(const float*)data; break;
    case LIBXS_DATATYPE_I64: result = (double)*(const long long*)data; break;
    case LIBXS_DATATYPE_I32: result = *(const int*)data; break;
    case LIBXS_DATATYPE_I16: result = *(const short*)data; break;
    case LIBXS_DATATYPE_I8: result = *(const signed char*)data; break;
    case LIBXS_DATATYPE_U64: result = (double)*(const unsigned long long*)data; break;
    case LIBXS_DATATYPE_U32: result = *(const unsigned int*)data; break;
    case LIBXS_DATATYPE_U16: result = *(const unsigned short*)data; break;
    case LIBXS_DATATYPE_U8: result = *(const unsigned char*)data; break;
    default: result = 0;
  }
  return result;
}


/* Average color (0 to 255 per channel) of the pixels [x0, x1) x [y0, y1); a non-finite value counts as lo. */
LIBXS_API_INLINE void internal_libxs_term_average(int rgb[3], const unsigned char* data, size_t stride,
  size_t ncomponents, libxs_data_t type, size_t x0, size_t x1, size_t y0, size_t y1, double lo, double hi)
{
  const size_t typesize = LIBXS_TYPESIZE(type);
  const double scale = (lo < hi ? 255.0 / (hi - lo) : 0);
  double sum[3] = { 0, 0, 0 };
  size_t x, y, c;
  for (y = y0; y < y1; ++y) {
    for (x = x0; x < x1; ++x) {
      const unsigned char* const pixel = data + y * stride + x * ncomponents * typesize;
      for (c = 0; c < 3; ++c) {
        const size_t k = (3 <= ncomponents ? c : 0);
        const double v = internal_libxs_mhd_value(pixel + k * typesize, type);
        sum[c] += (LIBXS_NOTNAN(v - v) ? v : lo);
      }
    }
  }
  for (c = 0; c < 3; ++c) {
    const double v = (sum[c] / ((x1 - x0) * (y1 - y0)) - lo) * scale + 0.5;
    rgb[c] = (int)LIBXS_CLMP(v, 0.0, 255.0);
  }
}


/* Code of the 256-color palette (6x6x6 cube and gray ramp) for a color (0 to 255 per channel). */
LIBXS_API_INLINE int internal_libxs_term_code(const int v[3])
{
  const int vmin = LIBXS_MIN(LIBXS_MIN(v[0], v[1]), v[2]), vmax = LIBXS_MAX(LIBXS_MAX(v[0], v[1]), v[2]);
  int result;
  if (vmax - vmin < 10 && 8 <= vmin && vmax <= 238) { /* gray ramp: 8 + 10 i */
    result = 232 + LIBXS_MIN(((v[0] + v[1] + v[2]) / 3 - 8 + 5) / 10, 23);
  }
  else result = 16 + 36 * ((v[0] * 5 + 127) / 255) + 6 * ((v[1] * 5 + 127) / 255) + (v[2] * 5 + 127) / 255;
  return result;
}


/* Mode of libxs_term_write: LIBXS_TERM (name or number) overrides the caller, except plain text (ASCII). */
LIBXS_API_INLINE libxs_term_mode_t internal_libxs_term_mode(const libxs_term_info_t* info)
{
  libxs_term_mode_t result = (NULL != info ? info->mode : LIBXS_TERM_RGB24);
  const char *const env = (LIBXS_TERM_ASCII != result ? getenv("LIBXS_TERM") : NULL);
  if (NULL != env) {
    if (0 == strcmp("rgb24", env) || 0 == strcmp("0", env)) result = LIBXS_TERM_RGB24;
    else if (0 == strcmp("rgb256", env) || 0 == strcmp("1", env)) result = LIBXS_TERM_RGB256;
    else if (0 == strcmp("ascii", env) || 0 == strcmp("2", env)) result = LIBXS_TERM_ASCII;
    else if (0 == strcmp("sixel", env) || 0 == strcmp("3", env)) result = LIBXS_TERM_SIXEL;
    else if (0 == strcmp("auto", env) || 0 == strcmp("4", env)) result = LIBXS_TERM_AUTO;
    else if (0 == strcmp("kitty", env) || 0 == strcmp("5", env)) result = LIBXS_TERM_KITTY;
  }
  return result;
}


/* Sixel of column x in a band of nrows: bit r is set if row r has the given palette code. */
LIBXS_API_INLINE int internal_libxs_term_sixel_bits(const unsigned char band[], size_t cols, size_t nrows,
  size_t x, int code)
{
  int result = 0;
  size_t r;
  for (r = 0; r < nrows; ++r) {
    if (code == band[r * cols + x]) result |= 1 << r;
  }
  return result;
}


/* Sixel image of cols x rows pixels, each the average of the data it covers, in bands of six rows. */
LIBXS_API_INLINE int internal_libxs_term_sixel(FILE* out, const unsigned char* data, size_t stride,
  size_t ncomponents, libxs_data_t type, size_t width, size_t height, size_t cols, size_t rows, double lo, double hi)
{
  unsigned char* const band = (unsigned char*)malloc(6 * cols);
  int result = EXIT_FAILURE;
  if (NULL != band) {
    unsigned char defined[256], used[256];
    size_t b, r, c, x, n;
    int code;
    memset(defined, 0, sizeof(defined));
    /* pixels a band leaves unset stay transparent (P2=1); raster attributes: square pixels, size */
    fprintf(out, "\033P0;1;0q\"1;1;%lu;%lu", (unsigned long)cols, (unsigned long)rows);
    for (b = 0; b < rows; b += 6) {
      const size_t nrows = LIBXS_MIN(rows - b, 6);
      memset(used, 0, sizeof(used));
      for (r = 0; r < nrows; ++r) {
        const size_t y0 = (b + r) * height / rows, y1 = LIBXS_MAX((b + r + 1) * height / rows, y0 + 1);
        for (c = 0; c < cols; ++c) {
          const size_t x0 = c * width / cols, x1 = LIBXS_MAX((c + 1) * width / cols, x0 + 1);
          int rgb[3];
          internal_libxs_term_average(rgb, data, stride, ncomponents, type, x0, x1, y0, y1, lo, hi);
          code = internal_libxs_term_code(rgb);
          band[r * cols + c] = (unsigned char)code;
          used[code] = 1;
        }
      }
      if (0 != b) fputc('-', out); /* next band */
      for (code = 0; code < 256; ++code) {
        if (0 != used[code]) {
          size_t end = cols; /* trailing columns without the color are left out */
          while (0 < end && 0 == internal_libxs_term_sixel_bits(band, cols, nrows, end - 1, code)) --end;
          if (0 == defined[code]) { /* the cube on even steps (not the levels of xterm) */
            const int gray = (232 <= code ? (((8 + 10 * (code - 232)) * 100 + 127) / 255) : -1);
            fprintf(out, "#%i;2;%i;%i;%i", code, 0 <= gray ? gray : ((code - 16) / 36) * 20,
              0 <= gray ? gray : ((code - 16) / 6 % 6) * 20, 0 <= gray ? gray : ((code - 16) % 6) * 20);
            defined[code] = 1;
          }
          fprintf(out, "#%i", code);
          for (x = 0; x < end; x += n) { /* run-length: a repeat count from four on */
            const int bits = internal_libxs_term_sixel_bits(band, cols, nrows, x, code);
            n = 1;
            while (x + n < end && bits == internal_libxs_term_sixel_bits(band, cols, nrows, x + n, code)) ++n;
            if (3 < n) fprintf(out, "!%lu%c", (unsigned long)n, 63 + bits);
            else for (c = 0; c < n; ++c) fputc(63 + bits, out);
          }
          fputc('$', out); /* back to the start of the band */
        }
      }
    }
    fputs("\033\\", out);
    free(band);
    result = EXIT_SUCCESS;
  }
  return result;
}


/**
 * Kitty graphics: image of cols x rows pixels in 24-bit color, each the average of the data it covers,
 * in chunks of 4096 base64 characters. An image sent again with the same id replaces it (animation).
 */
LIBXS_API_INLINE int internal_libxs_term_kitty(FILE* out, const unsigned char* data, size_t stride,
  size_t ncomponents, libxs_data_t type, size_t width, size_t height, size_t cols, size_t rows, double lo, double hi,
  unsigned int id)
{
  unsigned char chunk[3072]; /* a multiple of three bytes: whole base64 groups */
  char text[4097];
  const size_t total = 3 * cols * rows;
  size_t sent = 0, n = 0, r, c;
  int result = EXIT_SUCCESS;
  for (r = 0; r < rows && EXIT_SUCCESS == result; ++r) {
    const size_t y0 = r * height / rows, y1 = LIBXS_MAX((r + 1) * height / rows, y0 + 1);
    for (c = 0; c < cols && EXIT_SUCCESS == result; ++c) {
      const size_t x0 = c * width / cols, x1 = LIBXS_MAX((c + 1) * width / cols, x0 + 1);
      int rgb[3];
      internal_libxs_term_average(rgb, data, stride, ncomponents, type, x0, x1, y0, y1, lo, hi);
      chunk[n + 0] = (unsigned char)rgb[0];
      chunk[n + 1] = (unsigned char)rgb[1];
      chunk[n + 2] = (unsigned char)rgb[2];
      n += 3;
      if (sizeof(chunk) == n || total == sent + n) { /* m=1: more chunks follow; quiet (q=2): no reply */
        const int more = (total != sent + n);
        if (0 == sent) {
          fprintf(out, "\033_Ga=T,f=24,s=%lu,v=%lu,i=%u,q=2,m=%i;", (unsigned long)cols, (unsigned long)rows, id, more);
        }
        else fprintf(out, "\033_Gm=%i;", more);
        if (sizeof(text) > libxs_base64_encode(text, sizeof(text), chunk, n)) fputs(text, out);
        else result = EXIT_FAILURE;
        fputs("\033\\", out);
        sent += n;
        n = 0;
      }
    }
  }
  return result;
}


#if !defined(_WIN32)
/**
 * Cell height in pixels as the terminal reports it (CSI 16 t), zero without an answer, and its graphics:
 * 1 if it reports Sixel (attribute 4 of its device attributes, CSI c), 2 if it answers a query of kitty
 * graphics (APC G). The reply to the device attributes ends the wait (most terminals answer it),
 * otherwise a reply is expected within 100 ms.
 */
LIBXS_API_INLINE int internal_libxs_term_query(int* graphics)
{
  const int fd = open("/dev/tty", O_RDWR | O_NOCTTY);
  int result = 0;
  if (0 <= fd) {
    struct termios saved;
    /* a process in the background would be stopped (SIGTTOU) when changing the terminal */
    if (tcgetpgrp(fd) == getpgrp() && 0 == tcgetattr(fd, &saved)) {
      struct termios raw = saved;
      raw.c_lflag &= ~(tcflag_t)(ICANON | ECHO); /* the reply is neither line-buffered nor shown */
      raw.c_cc[VMIN] = 0;
      raw.c_cc[VTIME] = 0;
      if (0 == tcsetattr(fd, TCSANOW, &raw)) {
        const char *found = NULL, *attrs = NULL;
        static const char query[] = "\033[16t\033_Gi=31,s=1,v=1,a=q,t=d,f=24;AAAA\033\\\033[c";
        char reply[256];
        size_t n = 0;
        reply[0] = '\0';
        if ((ssize_t)(sizeof(query) - 1) == write(fd, query, sizeof(query) - 1)) {
          struct pollfd p;
          ssize_t m = 1;
          p.fd = fd;
          p.events = POLLIN;
          p.revents = 0;
          /* replies (ESC[6;height;widtht, ESC_Gi=31;OK, then ESC[?...c) may follow keys typed ahead */
          while (0 < m && n < sizeof(reply) - 1 && (NULL == attrs || NULL == strchr(attrs, 'c'))
            && 0 < poll(&p, 1, 100))
          {
            m = read(fd, reply + n, sizeof(reply) - 1 - n);
            if (0 < m) n += (size_t)m;
            reply[n] = '\0';
            found = strstr(reply, "\033[6;");
            attrs = strstr(reply, "\033[?");
          }
        }
        if (NULL != found && NULL != strchr(found, 't')) result = LIBXS_MAX(atoi(found + 4), 0);
        if (NULL != strstr(reply, "\033_Gi=31;OK")) *graphics |= 2;
        if (NULL != attrs && NULL != strchr(attrs, 'c')) { /* attributes separated by semicolons */
          const char* a = attrs + 3;
          while ('c' != *a && '\0' != *a) {
            char* end = NULL;
            const long value = strtol(a, &end, 10);
            if (4 == value && end != a) *graphics |= 1;
            a = (end != a ? end : a + 1);
            if (';' == *a) ++a;
          }
        }
        tcsetattr(fd, TCSANOW, &saved);
      }
    }
    close(fd);
  }
  return result;
}
#endif


/**
 * Cell height in pixels (zero: unknown): LIBXS_TERM_CELL ("H" or "WxH", zero disables), else asked if ask.
 * With graphics given, those of the terminal (see internal_libxs_term_query; asked if ask, even with
 * LIBXS_TERM_CELL).
 */
LIBXS_API_INLINE int internal_libxs_term_cell(FILE* out, int ask, int* graphics)
{
  /* cell: zero if not asked yet, negative without an answer (not asked again); known: graphics reported */
  static int cell = 0, known = 0, busy = 0;
  const char *const env = getenv("LIBXS_TERM_CELL");
  const int given = (NULL != env && '\0' != *env);
  int result = (int)LIBXS_ATOMIC_LOAD(&cell, LIBXS_ATOMIC_RELAXED);
#if !defined(_WIN32)
  if (0 != ask && 0 <= result && (0 == given || NULL != graphics) && 0 != isatty(fileno(out))) {
    if (1 == LIBXS_ATOMIC_ADD_FETCH(&busy, 1, LIBXS_ATOMIC_SEQ_CST)) { /* one asks, the others take what is known */
      int reported = 0;
      result = internal_libxs_term_query(&reported);
      if (0 >= result) result = -1;
      LIBXS_ATOMIC_STORE(&known, reported, LIBXS_ATOMIC_RELAXED);
      LIBXS_ATOMIC_STORE(&cell, result, LIBXS_ATOMIC_RELAXED);
    }
    LIBXS_ATOMIC_SUB_FETCH(&busy, 1, LIBXS_ATOMIC_SEQ_CST);
  }
#else
  LIBXS_UNUSED(out);
  LIBXS_UNUSED(ask);
#endif
  if (NULL != graphics) *graphics = (int)LIBXS_ATOMIC_LOAD(&known, LIBXS_ATOMIC_RELAXED);
  if (0 != given) {
    const char *const x = strchr(env, 'x');
    result = atoi(NULL != x ? (x + 1) : env);
  }
  return LIBXS_MAX(result, 0);
}


/* Id of a kitty image: a new one at the start of an image or animation (ask), else the current (a frame replaces it). */
LIBXS_API_INLINE unsigned int internal_libxs_term_id(int ask)
{
  static unsigned int id = 0;
  unsigned int result;
  if (0 != ask) { /* this process's ids: its id in the upper bits (unlikely another's) */
    result = LIBXS_ATOMIC_ADD_FETCH(&id, 1, LIBXS_ATOMIC_SEQ_CST);
    result = ((libxs_pid() & 0xFFFFu) << 16) | (result & 0xFFFFu);
  }
  else result = ((libxs_pid() & 0xFFFFu) << 16) | (LIBXS_ATOMIC_LOAD(&id, LIBXS_ATOMIC_RELAXED) & 0xFFFFu);
  return (0 != result ? result : 1);
}


LIBXS_API int libxs_term_write(FILE* stream, const size_t size[], const size_t pitch[],
  size_t ncomponents, libxs_data_t type, const void* data, const libxs_term_info_t* info)
{
  const char ramp[] = " .:-=+*#%@";
  const size_t typesize = LIBXS_TYPESIZE(type);
  FILE* const out = (NULL != stream ? stream : stdout);
  int result = -1;
  if (NULL != size && 0 != size[0] && 0 != size[1] && NULL != data && 0 != typesize
    && (1 == ncomponents || 3 == ncomponents || 4 == ncomponents) && (NULL == pitch || size[0] <= pitch[0]))
  {
    const size_t width = size[0], height = size[1], stride = ncomponents * typesize * (NULL != pitch ? pitch[0] : width);
    /* the terminal is asked at the start of an image or animation (not rewinding) */
    const int ask = (NULL == info || 0 >= info->rewind);
    const libxs_term_mode_t asked = internal_libxs_term_mode(info);
    int reported = 0;
    const int known = (LIBXS_TERM_AUTO == asked ? internal_libxs_term_cell(out, ask, &reported) : 0);
    const libxs_term_mode_t mode = (LIBXS_TERM_AUTO != asked ? asked
      : (0 != (2 & reported) ? LIBXS_TERM_KITTY : (0 != (1 & reported) ? LIBXS_TERM_SIXEL : LIBXS_TERM_RGB24)));
    const int sixel = (LIBXS_TERM_SIXEL == mode || LIBXS_TERM_KITTY == mode); /* pixels, not cells */
    /* graphics: columns are pixels if the caller asked for the mode; cells (LIBXS_TERM or auto) give full resolution */
    const int pixels = (0 != sixel && NULL != info && mode == info->mode && 0 < info->columns);
    const size_t request = (0 != pixels ? (size_t)info->columns
      : (0 != sixel ? width : (NULL != info && 0 < info->columns ? (size_t)info->columns : 80)));
    const size_t cols = LIBXS_MIN(request, width);
    const size_t rows = LIBXS_MAX((size_t)((double)height * cols / width / (0 != sixel ? 1 : 2) + 0.5), 1);
    /* an odd height at full resolution leaves the last half-cell blank */
    const size_t halves = LIBXS_MIN(2 * rows, height);
    int found = 0;
    double lo = 0, hi = 255;
    size_t r, c, k, y;
    if (NULL != info && info->range[0] < info->range[1]) {
      lo = info->range[0];
      hi = info->range[1];
    }
    else if (LIBXS_DATATYPE_U8 != type) { /* scan the data: color channels alike, finite values */
      for (y = 0; y < height; ++y) {
        const unsigned char* const row = (const unsigned char*)data + y * stride;
        for (c = 0; c < width * ncomponents; ++c) {
          const double v = internal_libxs_mhd_value(row + c * typesize, type);
          if (3 != c % ncomponents && LIBXS_NOTNAN(v - v)) {
            if (0 == found) { lo = hi = v; found = 1; }
            else if (v < lo) lo = v;
            else if (hi < v) hi = v;
          }
        }
      }
    }
    if (0 != sixel) { /* rows it spans: by cell height (asked at the start of an animation), else a still image */
      const int cell = (LIBXS_TERM_AUTO != asked ? internal_libxs_term_cell(out, ask, NULL) : known);
      const size_t height_px = (LIBXS_TERM_SIXEL == mode ? LIBXS_UP(rows, 6) : rows); /* Sixel: bands of six */
      const int span = (0 < cell ? (int)((height_px + (size_t)cell - 1) / (size_t)cell) : 0);
      if (0 < span) { /* rows reserved (may scroll), cursor saved at the top: same place, whatever the terminal */
        if (NULL != info && 0 < info->rewind) fprintf(out, "\033[%iA", info->rewind);
        for (r = 0; r < (size_t)span; ++r) fputc('\n', out);
        fprintf(out, "\033[%iA\0337", span);
      }
      if (EXIT_SUCCESS == (LIBXS_TERM_SIXEL == mode
        ? internal_libxs_term_sixel(out, (const unsigned char*)data, stride, ncomponents, type,
            width, height, cols, rows, lo, hi)
        : internal_libxs_term_kitty(out, (const unsigned char*)data, stride, ncomponents, type,
            width, height, cols, rows, lo, hi, internal_libxs_term_id(ask))))
      {
        if (0 < span) fprintf(out, "\0338\033[%iB\r", span); /* below the image */
        else fputc('\n', out);
        result = span;
      }
    }
    else {
      /* a log (ASCII) cannot be overdrawn: no escape sequence */
      if (NULL != info && 0 < info->rewind && LIBXS_TERM_ASCII != mode) {
        fprintf(out, "\033[%iA", info->rewind);
      }
      for (r = 0; r < rows; ++r) {
        int last[2] = { -1, -1 }; /* colors in effect (foreground, background): the reset ends each row */
        for (c = 0; c < cols; ++c) {
          const size_t x0 = c * width / cols, x1 = LIBXS_MAX((c + 1) * width / cols, x0 + 1);
          const int blank = (halves <= 2 * r + 1); /* lower half beyond the image */
          int rgb[2][3];
          for (k = 0; k < 2; ++k) { /* upper and lower half of the cell */
            if (0 == k || 0 == blank) {
              const size_t y0 = LIBXS_MIN((2 * r + k) * height / halves, height - 1);
              const size_t y1 = LIBXS_MAX((2 * r + k + 1) * height / halves, y0 + 1);
              internal_libxs_term_average(rgb[k], (const unsigned char*)data, stride, ncomponents, type,
                x0, x1, y0, y1, lo, hi);
            }
            else memcpy(rgb[k], rgb[0], sizeof(rgb[0])); /* luma of the upper half alone */
          }
          if (LIBXS_TERM_ASCII == mode) {
            const int luma = (299 * (rgb[0][0] + rgb[1][0]) + 587 * (rgb[0][1] + rgb[1][1])
                            + 114 * (rgb[0][2] + rgb[1][2])) / 2000;
            fputc(ramp[luma * (int)(sizeof(ramp) - 2) / 255], out);
          }
          else { /* a color is only written if it differs from the one in effect */
            int key[2];
            for (k = 0; k < 2; ++k) {
              const int* const v = rgb[k];
              if (1 == k && 0 != blank) key[k] = -2; /* default background */
              else if (LIBXS_TERM_RGB256 == mode) key[k] = internal_libxs_term_code(v);
              else key[k] = (v[0] << 16) | (v[1] << 8) | v[2];
            }
            if (key[0] != last[0]) {
              if (LIBXS_TERM_RGB256 == mode) fprintf(out, "\033[38;5;%im", key[0]);
              else fprintf(out, "\033[38;2;%i;%i;%im", rgb[0][0], rgb[0][1], rgb[0][2]);
              last[0] = key[0];
            }
            if (key[1] != last[1]) {
              if (-2 == key[1]) fputs("\033[49m", out);
              else if (LIBXS_TERM_RGB256 == mode) fprintf(out, "\033[48;5;%im", key[1]);
              else fprintf(out, "\033[48;2;%i;%i;%im", rgb[1][0], rgb[1][1], rgb[1][2]);
              last[1] = key[1];
            }
            fputs("\342\226\200", out);
          }
        }
        fputs(LIBXS_TERM_ASCII != mode ? "\033[0m\n" : "\n", out);
      }
      result = (int)rows;
    }
    fflush(out);
  }
  return result;
}
