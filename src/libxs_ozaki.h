/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef LIBXS_OZAKI_INTERNAL_H
#define LIBXS_OZAKI_INTERNAL_H

#include <libxs/libxs_ozaki.h>
#include <libxs/libxs_malloc.h>
#include <libxs/libxs_math.h>
#include <libxs/libxs_perm.h>
#include "libxs_gemm_internal.h"

/* tile of the host kernels (the panels require 16x16 and K-blocks of 16, 32, or 64) */
#if !defined(LIBXS_OZAKI_BLOCK_M)
# define LIBXS_OZAKI_BLOCK_M 16
#endif
#if !defined(LIBXS_OZAKI_BLOCK_N)
# define LIBXS_OZAKI_BLOCK_N 16
#endif
#if !defined(LIBXS_OZAKI_BLOCK_K)
# define LIBXS_OZAKI_BLOCK_K 16
#endif
/* K per preprocessing pass by default (libxs_ozaki_config_t: maxk) */
#if !defined(LIBXS_OZAKI_KGROUP)
# define LIBXS_OZAKI_KGROUP 32768
#endif

/**
 * Per precision: libxs_ozaki.c includes libxs_ozaki_real.h once per INTERNAL_OZAKI_REAL
 * (double, float), and the macros below are expanded where they are used, i.e., per inclusion.
 * Hence no #if on them outside of a function body, and pragmas take the *_CAP or *_AVG constants.
 */
#define INTERNAL_OZAKI_ISDOUBLE_double 1
#define INTERNAL_OZAKI_ISDOUBLE_float 0
#define INTERNAL_OZAKI_IS_DOUBLE LIBXS_CONCATENATE(INTERNAL_OZAKI_ISDOUBLE_, INTERNAL_OZAKI_REAL)
#define INTERNAL_OZAKI_FN(NAME) LIBXS_CONCATENATE(internal_libxs_, LIBXS_TPREFIX(INTERNAL_OZAKI_REAL, NAME))
#define INTERNAL_OZAKI_MANT_BITS (INTERNAL_OZAKI_IS_DOUBLE ? 52 : 23)
#define INTERNAL_OZAKI_EXP_BIAS (INTERNAL_OZAKI_IS_DOUBLE ? 1023 : 127)
#define INTERNAL_OZAKI_BIAS_PLUS_MANT (INTERNAL_OZAKI_EXP_BIAS + INTERNAL_OZAKI_MANT_BITS)
#define INTERNAL_OZAKI_EXP_MASK (2U * INTERNAL_OZAKI_EXP_BIAS + 1U)
#define INTERNAL_OZAKI1_MAXSLICES (INTERNAL_OZAKI_IS_DOUBLE ? 16 : 8)
#define INTERNAL_OZAKI1_NSLICES (INTERNAL_OZAKI_IS_DOUBLE ? 8 : 4)
#define INTERNAL_OZAKI2_NMODULI_MAX (INTERNAL_OZAKI_IS_DOUBLE ? 20 : 12)
#define INTERNAL_OZAKI2_NMODULI (INTERNAL_OZAKI_IS_DOUBLE ? 16 : 9)
#define INTERNAL_OZAKI1_MAXSLICES_CAP 16
#define INTERNAL_OZAKI1_NSLICES_AVG 8
#define INTERNAL_OZAKI2_NMODULI_CAP 20
#define INTERNAL_OZAKI2_NMODULI_AVG 16

/* LIBXSMM's datatypes and flags (libxsmm_typedefs.h), reached through libxs_xgemm_dispatch_t */
#define INTERNAL_OZAKI_XSMM_I32 8
#define INTERNAL_OZAKI_XSMM_I8 12
#define INTERNAL_OZAKI_XSMM_U8 13
#define INTERNAL_OZAKI_XSMM_BETA_0 4
#define INTERNAL_OZAKI_XSMM_VNNI_A 256

/* schedule eventually impacting run-to-run reproducible results */
#define INTERNAL_OZAKI_OMP_SCHEDULE schedule(static)

/**
 * Runtime flag-set controlling the Ozaki scheme 1 (libxs_ozaki_config_t: triangular).
 * Bit 0 (1): TRIANGULAR  - iterate upper triangle of slice-pair matrix
 * Bit 1 (2): SYMMETRIZE  - compute mirror D(sb,sa) for off-diagonal pairs
 *
 * Only 0 and 3 are correct. TRIANGULAR alone never visits the pairs below
 * the diagonal and drops their contribution; SYMMETRIZE alone visits every
 * pair and then adds the mirror, counting the off-diagonal ones twice. A
 * value of 1 or 2 is therefore refused rather than obeyed.
 *
 * The trim (libxs_ozaki_config_t) drops the T least significant
 * diagonals: pairs with sa + sb > 2*(S-1) - T are skipped. Default 0
 * means exact (all pairs). Each dropped diagonal loses ~7 bits.
 */
#define INTERNAL_OZAKI1_TRIANGULAR 1
#define INTERNAL_OZAKI1_SYMMETRIZE 2
#define INTERNAL_OZAKI1_DEFAULT (INTERNAL_OZAKI1_TRIANGULAR | INTERNAL_OZAKI1_SYMMETRIZE)
/**
 * Size at or above which INTERNAL_OZAKI1_DEFAULT stops paying, so the full S^2 loop is
 * used instead. Both settings compute the same GEMMs; the triangular form
 * halves loop iterations and accumulation traffic but pairs a swapped-index
 * GEMM with each mirror, which disturbs the access pattern that tile-first
 * accumulation depends on. That trade only wins where the datapath is not
 * already compute-bound, which is small problems. Measured end-to-end, the
 * sign of the effect flips between 1024 and 2048 on every device tried, so
 * a size test needs no device knowledge. Override with LIBXS_OZAKI_SYM_XOVER.
 *
 * The test is strict, so this names the first size that takes the full loop:
 * 1024 still wants the triangular form on every device measured (1.02 to
 * 1.27), and 2048 is where it stops paying.
 */
#define INTERNAL_OZAKI1_XOVER_DEFAULT 2048

/**
 * Scalar int8 GEMM fallback: C[M,N] += A[M,K] * B'[N,K] via per-element
 * dot product. Used for edge tiles where N < LIBXS_OZAKI_BLOCK_N (panel path not
 * applicable). Auto-vectorizable inner loop.
 */
#define INTERNAL_OZAKI_GEMM_INT8_BODY(ELEM_T, DOT_FN) \
  { \
    int int8_mi_, int8_nj_, int8_kb_; \
    LIBXS_ASSERT('N' == transa || 'n' == transa); \
    LIBXS_ASSERT('T' == transb || 't' == transb); \
    LIBXS_ASSERT(0 == (K % LIBXS_OZAKI_BLOCK_K)); \
    LIBXS_UNUSED(transa); \
    LIBXS_UNUSED(transb); \
    LIBXS_PRAGMA_LOOP_COUNT(1, LIBXS_OZAKI_BLOCK_M, LIBXS_OZAKI_BLOCK_M) \
    for (int8_mi_ = 0; int8_mi_ < M; ++int8_mi_) { \
      int32_t* const int8_crow_ = c + int8_mi_ * ldc; \
      const ELEM_T* const int8_arow_ = a + int8_mi_ * lda; \
      if (0 == beta) { \
        LIBXS_PRAGMA_LOOP_COUNT(1, LIBXS_OZAKI_BLOCK_N, LIBXS_OZAKI_BLOCK_N) \
        for (int8_nj_ = 0; int8_nj_ < N; ++int8_nj_) int8_crow_[int8_nj_] = 0; \
      } \
      for (int8_kb_ = 0; int8_kb_ < K; int8_kb_ += LIBXS_OZAKI_BLOCK_K) { \
        const ELEM_T* const int8_ak_ = int8_arow_ + int8_kb_; \
        LIBXS_PRAGMA_LOOP_COUNT(1, LIBXS_OZAKI_BLOCK_N, LIBXS_OZAKI_BLOCK_N) \
        for (int8_nj_ = 0; int8_nj_ < N; ++int8_nj_) { \
          int8_crow_[int8_nj_] += DOT_FN(int8_ak_, b + int8_nj_ * ldb + int8_kb_); \
        } \
      } \
    } \
  }

#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
# define INTERNAL_OZAKI_GATHER_VIDX(LDB) \
    _mm512_mullo_epi32( \
      _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), \
      _mm512_set1_epi32((int)(LDB)))

# define INTERNAL_OZAKI_REFORMAT_B_IMPL(VIDX, B, KB, N, BUF, KCHUNK) \
    do { \
      int rf_kk_; \
      for (rf_kk_ = 0; rf_kk_ < (KCHUNK); rf_kk_ += 4) { \
        _mm512_store_si512((__m512i*)((BUF) + (rf_kk_ >> 2) * (N)), \
          _mm512_i32gather_epi32(VIDX, (const char*)(B) + (KB) + rf_kk_, 1)); \
      } \
    } while (0)

# define INTERNAL_OZAKI_REFORMAT_B_XOR_IMPL(VIDX, B, KB, N, BUF, KCHUNK) \
    do { \
      const __m512i rf_xor_ = _mm512_set1_epi32((int32_t)0x80808080); \
      int rf_kk_; \
      for (rf_kk_ = 0; rf_kk_ < (KCHUNK); rf_kk_ += 4) { \
        _mm512_store_si512((__m512i*)((BUF) + (rf_kk_ >> 2) * (N)), \
          _mm512_xor_si512(_mm512_i32gather_epi32(VIDX, (const char*)(B) + (KB) + rf_kk_, 1), rf_xor_)); \
      } \
    } while (0)
#endif

#define INTERNAL_OZAKI_AMX_TILE_C 0
#define INTERNAL_OZAKI_AMX_TILE_A 1
#define INTERNAL_OZAKI_AMX_TILE_B 2
#define INTERNAL_OZAKI_AMX_TILE_AT 3
#define INTERNAL_OZAKI_AMX_TILE_BT 4

/**
 * Dispatch helper: select BSSD (native int8) vs VNNI (base AVX-512).
 * Arguments are statement blocks (may contain do{}while(0) macros).
 */
#if (LIBXS_X86_AVX512_INT8 <= LIBXS_STATIC_TARGET_ARCH) || (LIBXS_X86_AVX512_INT8 <= LIBXS_MAX_STATIC_TARGET_ARCH)
# define INTERNAL_OZAKI_DISPATCH_I8(BSSD_CALL, VNNI_CALL) \
    if (LIBXS_X86_AVX512_INT8 <= tarch) { BSSD_CALL; } else { VNNI_CALL; }
#else
# define INTERNAL_OZAKI_DISPATCH_I8(BSSD_CALL, VNNI_CALL) { VNNI_CALL; }
#endif

/* Non-zero if the 512-bit VNNI panels may execute (compile-time true if implied by the baseline). */
#if (LIBXS_X86_AVX512 <= LIBXS_STATIC_TARGET_ARCH)
# define INTERNAL_OZAKI_VNNI512 1
#else
# define INTERNAL_OZAKI_VNNI512 (LIBXS_X86_AVX512 <= tarch)
#endif

/**
 * Number of (mi,nj) elements processed in one Garner reconstruction batch.
 * Batching exposes data-parallelism across independent elements so the
 * compiler can auto-vectorize the per-element Garner inner loop.
 */
#if !defined(LIBXS_OZAKI2_BATCH)
# define LIBXS_OZAKI2_BATCH 16
#endif

#define INTERNAL_OZAKI2_AMX_NACC 6
/* Below this problem size (cube root of M*N*K) AMX loses to VNNI by up to 1.6x, above it wins up to 4x */
#define INTERNAL_OZAKI2_AMX_MIN 640

/* VPDPBUUD can be compiled (it runs if the CPU has AVX512_INT8) */
#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K) && \
  (LIBXS_X86_AVX512_INT8 <= LIBXS_MAX_STATIC_TARGET_ARCH)
# define INTERNAL_OZAKI2_BUUD
#endif

/**
 * Hierarchical CRT: two-level Garner reconstruction.
 * Level 1: INTERNAL_OZAKI2_HIER_GS moduli per group (small Garner, 32-bit).
 * Level 2: Garner over INTERNAL_OZAKI2_HIER_NGROUPS group-moduli (32-bit, 64-bit Barrett).
 */
#define INTERNAL_OZAKI2_HIER_GS 4
#define INTERNAL_OZAKI2_HIER_NGROUPS_MAX ((INTERNAL_OZAKI2_NMODULI_CAP + INTERNAL_OZAKI2_HIER_GS - 1) / INTERNAL_OZAKI2_HIER_GS)
#define INTERNAL_OZAKI2_HIER_L2_HORNER_GROUP 2

/** Sign folding for residue storage: additive inverse (p - r) for negatives. */
#define INTERNAL_OZAKI2_SIGN_FOLD(SIGN, RES, PIDX) ((internal_libxs_ozaki2_res_t)(((SIGN) < 0 && 0 != (RES)) ? (internal_libxs_ozaki2_moduli[(PIDX)] - (RES)) : (RES)))


/** What a host engine needs for one call (resolved from the handle, libxs_ozaki.c). */
typedef struct internal_libxs_ozaki_call_t {
  libxs_malloc_pool_t* pool;
  libxs_xgemm_dispatch_t xdispatch; /* LIBXSMM's int8 kernels, NULL if none */
  int xpf; /* VNNI pack factor of LIBXSMM's int8 kernels */
  int tarch, amx, decay;
  int n, flags, trim, maxk;
} internal_libxs_ozaki_call_t;

/** LIBXSMM int8 kernels for one K extent: full and edge row tiles, indexed by beta (0 or 1). */
typedef struct internal_libxs_ozaki_xsmm_t {
  libxs_gemm_xfn_t full[2], edge[2];
  int pf; /* VNNI pack factor of the target */
} internal_libxs_ozaki_xsmm_t;

typedef uint8_t internal_libxs_ozaki2_res_t;

/* AMX tile configuration (palette 1) */
typedef struct internal_libxs_ozaki_amx_tilecfg_t {
  uint8_t data[64];
} internal_libxs_ozaki_amx_tilecfg_t;

/**
 * Chinese Remainder Theorem (CRT) moduli and precomputed Barrett tables:
 * 20 pairwise coprime moduli <= 256, not necessarily prime (256=2^8,
 * 243=3^5, 169=13^2); the largest prime power of each prime that fits
 * maximizes bits per channel.
 *
 * Unsigned residues [0, p-1] encode the sign via the modular additive
 * inverse (p - r == -r mod p), which enables u8*u8 VNNI via VPDPBUSD with
 * B-side bias correction. Signed moduli <= 128 would need fp64 19 (vs 16)
 * and fp32 10 (vs 9). Safe K without chunking: ~33K (255^2 * K per int32
 * accumulator).
 *
 * P = prod(m_i) must exceed 2 * LIBXS_OZAKI_BLOCK_K * (2^(MANT+1))^2 to represent
 * signed dot products without aliasing.
 */
static const uint16_t internal_libxs_ozaki2_moduli[] = {
  256, 251, 243, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173, 169, 167, 163};
static const uint32_t internal_libxs_ozaki2_rcp[] = {(uint32_t)(0x100000000ULL / 256), (uint32_t)(0x100000000ULL / 251),
  (uint32_t)(0x100000000ULL / 243), (uint32_t)(0x100000000ULL / 241), (uint32_t)(0x100000000ULL / 239),
  (uint32_t)(0x100000000ULL / 233), (uint32_t)(0x100000000ULL / 229), (uint32_t)(0x100000000ULL / 227),
  (uint32_t)(0x100000000ULL / 223), (uint32_t)(0x100000000ULL / 211), (uint32_t)(0x100000000ULL / 199),
  (uint32_t)(0x100000000ULL / 197), (uint32_t)(0x100000000ULL / 193), (uint32_t)(0x100000000ULL / 191),
  (uint32_t)(0x100000000ULL / 181), (uint32_t)(0x100000000ULL / 179), (uint32_t)(0x100000000ULL / 173),
  (uint32_t)(0x100000000ULL / 169), (uint32_t)(0x100000000ULL / 167), (uint32_t)(0x100000000ULL / 163)};
static const uint32_t internal_libxs_ozaki2_pow18[] = {
  0U /* 256 */, 100U /* 251 */, 190U /* 243 */, 177U /* 241 */, 200U /* 239 */, 19U /* 233 */, 168U /* 229 */, 186U /* 227 */,
  119U /* 223 */, 82U /* 211 */, 61U /* 199 */, 134U /* 197 */, 50U /* 193 */, 92U /* 191 */, 56U /* 181 */, 88U /* 179 */,
  49U /* 173 */, 25U /* 169 */, 121U /* 167 */, 40U /* 163 */
};
static const uint32_t internal_libxs_ozaki2_pow36[] = {
  0U /* 256 */, 211U /* 251 */, 136U /* 243 */, 240U /* 241 */, 87U /* 239 */, 128U /* 233 */, 57U /* 229 */, 92U /* 227 */,
  112U /* 223 */, 183U /* 211 */, 139U /* 199 */, 29U /* 197 */, 184U /* 193 */, 60U /* 191 */, 59U /* 181 */, 47U /* 179 */,
  152U /* 173 */, 118U /* 169 */, 112U /* 167 */, 133U /* 163 */
};

/** Real GEMM of a handle (device or host), also behind the block embedding of complex GEMMs (libxs_ozaki.c). */
LIBXS_API_INLINE int internal_libxs_ozaki_real(libxs_ozaki_t* ozaki, libxs_data_t datatype, char transa, char transb,
  int m, int n, int k, const void* alpha, const void* a, int lda, const void* b, int ldb,
  const void* beta, void* c, int ldc);


/* Scalar int8 dot product fallback (auto-vectorizable). */
LIBXS_API_INLINE int32_t internal_libxs_ozaki_dot_i8_sw(const int8_t a[LIBXS_OZAKI_BLOCK_K], const int8_t b[LIBXS_OZAKI_BLOCK_K])
{
  int32_t dot = 0;
  int kk;
  for (kk = 0; kk < LIBXS_OZAKI_BLOCK_K; ++kk) {
    dot += (int32_t)a[kk] * (int32_t)b[kk];
  }
  return dot;
}

/* Scalar u8 dot product fallback (auto-vectorizable). */
LIBXS_API_INLINE int32_t internal_libxs_ozaki_dot_u8_sw(const uint8_t a[LIBXS_OZAKI_BLOCK_K], const uint8_t b[LIBXS_OZAKI_BLOCK_K])
{
  int32_t dot = 0;
  int kk;
  for (kk = 0; kk < LIBXS_OZAKI_BLOCK_K; ++kk) {
    dot += (int32_t)a[kk] * (int32_t)b[kk];
  }
  return dot;
}


/**
 * Panel GEMM kernels: accumulate N=16 output columns simultaneously
 * using broadcast-A + VNNI dot-product-accumulate (no horizontal
 * reduction). B is reformatted to VNNI dword packing on the fly:
 * b_vnni[K/4][16] where each int32 holds 4 consecutive K-bytes
 * from one B column. This layout matches AMX tile-B format.
 */
#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)

/* B (LIBXS_OZAKI_BLOCK_N columns at stride LDB) as dwords of 4 values for LIBXS_OZAKI_BLOCK_K values at KB, i.e., the VNNI panel layout */
LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512) void internal_libxs_ozaki_reformat_b(const void* b, int ldb, int kb,
  int32_t* buf)
{
  const __m512i vidx = INTERNAL_OZAKI_GATHER_VIDX(ldb);
  INTERNAL_OZAKI_REFORMAT_B_IMPL(vidx, b, kb, LIBXS_OZAKI_BLOCK_N, buf, LIBXS_OZAKI_BLOCK_K);
}

/* s8*s8 panel via DPBSSD (AVX-VNNI-INT8, 512-bit EVEX). */
# if (LIBXS_X86_AVX512_INT8 <= LIBXS_MAX_STATIC_TARGET_ARCH)
LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512_INT8) void internal_libxs_ozaki_panel_i8_bssd(int M, int N, int K,
  const int8_t* a, int lda, const int32_t* b, int ldb, int beta, int32_t* c, int ldc)
{
  __m512i acc[LIBXS_OZAKI_BLOCK_M];
  int mi, kb;
  int kk;
  for (mi = 0; mi < M; ++mi) {
    acc[mi] = (0 != beta) ? _mm512_loadu_si512((__m512i*)(c + mi * ldc)) : _mm512_setzero_si512();
  }
  for (kb = 0; kb < K; kb += LIBXS_OZAKI_BLOCK_K) {
    for (kk = 0; kk < LIBXS_OZAKI_BLOCK_K; kk += 4) {
      const __m512i vb = _mm512_load_si512((const __m512i*)(b + ((kb + kk) >> 2) * ldb));
      LIBXS_PRAGMA_LOOP_COUNT(1, LIBXS_OZAKI_BLOCK_M, LIBXS_OZAKI_BLOCK_M)
      for (mi = 0; mi < M; ++mi) {
        const __m512i va = _mm512_set1_epi32(*(const int32_t*)(a + (long)mi * lda + kb + kk));
        acc[mi] = _mm512_dpbssd_epi32(acc[mi], va, vb);
      }
    }
  }
  for (mi = 0; mi < M; ++mi) {
    _mm512_storeu_si512((__m512i*)(c + mi * ldc), acc[mi]);
  }
}

LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512_INT8) void internal_libxs_ozaki_panel_i8_bssd_fused(int M, int N,
  int K, const int8_t* a1, int lda1, const int32_t* b1, int ldb1,
  const int8_t* a2, int lda2, const int32_t* b2, int ldb2,
  int beta, int32_t* c, int ldc)
{
  __m512i acc[LIBXS_OZAKI_BLOCK_M];
  int mi, kb;
  int kk;
  for (mi = 0; mi < M; ++mi) {
    acc[mi] = (0 != beta) ? _mm512_loadu_si512((__m512i*)(c + mi * ldc)) : _mm512_setzero_si512();
  }
  for (kb = 0; kb < K; kb += LIBXS_OZAKI_BLOCK_K) {
    for (kk = 0; kk < LIBXS_OZAKI_BLOCK_K; kk += 4) {
      const __m512i vb1 = _mm512_load_si512((const __m512i*)(b1 + ((kb + kk) >> 2) * ldb1));
      const __m512i vb2 = _mm512_load_si512((const __m512i*)(b2 + ((kb + kk) >> 2) * ldb2));
      LIBXS_PRAGMA_LOOP_COUNT(1, LIBXS_OZAKI_BLOCK_M, LIBXS_OZAKI_BLOCK_M)
      for (mi = 0; mi < M; ++mi) {
        const __m512i va1 = _mm512_set1_epi32(*(const int32_t*)(a1 + (long)mi * lda1 + kb + kk));
        const __m512i va2 = _mm512_set1_epi32(*(const int32_t*)(a2 + (long)mi * lda2 + kb + kk));
        acc[mi] = _mm512_dpbssd_epi32(acc[mi], va1, vb1);
        acc[mi] = _mm512_dpbssd_epi32(acc[mi], va2, vb2);
      }
    }
  }
  for (mi = 0; mi < M; ++mi) {
    _mm512_storeu_si512((__m512i*)(c + mi * ldc), acc[mi]);
  }
}
# endif /* AVX512_INT8 panel i8 */


/**
 * s8*s8 panel via DPBUSD with bias correction (base AVX-512 VNNI).
 * DPBUSD computes u8*s8; XOR A with 0x80 converts s8 to u8, then
 * subtract 128 * column_sum(B) to correct. Column sum is computed
 * once across all K using DPBUSD(ones, B).
 */
LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512) void internal_libxs_ozaki_panel_i8_vnni(int M, int N, int K,
  const int8_t* a, int lda, const int32_t* b, int ldb, int beta, int32_t* c, int ldc)
{
  const __m512i bias = _mm512_set1_epi32((int32_t)0x80808080);
  const __m512i ones = _mm512_set1_epi32(0x01010101);
  __m512i acc[LIBXS_OZAKI_BLOCK_M];
  __m512i bsum = _mm512_setzero_si512();
  int mi, kb;
  int kk;
  for (mi = 0; mi < M; ++mi) {
    acc[mi] = (0 != beta) ? _mm512_loadu_si512((__m512i*)(c + mi * ldc)) : _mm512_setzero_si512();
  }
  for (kb = 0; kb < K; kb += LIBXS_OZAKI_BLOCK_K) {
    for (kk = 0; kk < LIBXS_OZAKI_BLOCK_K; kk += 4) {
      const __m512i vb = _mm512_load_si512((const __m512i*)(b + ((kb + kk) >> 2) * ldb));
      bsum = _mm512_dpbusd_epi32(bsum, ones, vb);
      LIBXS_PRAGMA_LOOP_COUNT(1, LIBXS_OZAKI_BLOCK_M, LIBXS_OZAKI_BLOCK_M)
      for (mi = 0; mi < M; ++mi) {
        const __m512i va = _mm512_xor_si512(_mm512_set1_epi32(*(const int32_t*)(a + (long)mi * lda + kb + kk)), bias);
        acc[mi] = _mm512_dpbusd_epi32(acc[mi], va, vb);
      }
    }
  }
  {
    const __m512i correction = _mm512_mullo_epi32(_mm512_set1_epi32(128), bsum);
    for (mi = 0; mi < M; ++mi) {
      acc[mi] = _mm512_sub_epi32(acc[mi], correction);
      _mm512_storeu_si512((__m512i*)(c + mi * ldc), acc[mi]);
    }
  }
}

LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512) void internal_libxs_ozaki_panel_i8_vnni_fused(int M, int N, int K,
  const int8_t* a1, int lda1, const int32_t* b1, int ldb1,
  const int8_t* a2, int lda2, const int32_t* b2, int ldb2,
  int beta, int32_t* c, int ldc)
{
  const __m512i bias = _mm512_set1_epi32((int32_t)0x80808080);
  const __m512i ones = _mm512_set1_epi32(0x01010101);
  __m512i acc[LIBXS_OZAKI_BLOCK_M];
  __m512i bsum1 = _mm512_setzero_si512();
  __m512i bsum2 = _mm512_setzero_si512();
  int mi, kb;
  int kk;
  for (mi = 0; mi < M; ++mi) {
    acc[mi] = (0 != beta) ? _mm512_loadu_si512((__m512i*)(c + mi * ldc)) : _mm512_setzero_si512();
  }
  for (kb = 0; kb < K; kb += LIBXS_OZAKI_BLOCK_K) {
    for (kk = 0; kk < LIBXS_OZAKI_BLOCK_K; kk += 4) {
      const __m512i vb1 = _mm512_load_si512((const __m512i*)(b1 + ((kb + kk) >> 2) * ldb1));
      const __m512i vb2 = _mm512_load_si512((const __m512i*)(b2 + ((kb + kk) >> 2) * ldb2));
      bsum1 = _mm512_dpbusd_epi32(bsum1, ones, vb1);
      bsum2 = _mm512_dpbusd_epi32(bsum2, ones, vb2);
      LIBXS_PRAGMA_LOOP_COUNT(1, LIBXS_OZAKI_BLOCK_M, LIBXS_OZAKI_BLOCK_M)
      for (mi = 0; mi < M; ++mi) {
        const __m512i va1 = _mm512_xor_si512(_mm512_set1_epi32(*(const int32_t*)(a1 + (long)mi * lda1 + kb + kk)), bias);
        const __m512i va2 = _mm512_xor_si512(_mm512_set1_epi32(*(const int32_t*)(a2 + (long)mi * lda2 + kb + kk)), bias);
        acc[mi] = _mm512_dpbusd_epi32(acc[mi], va1, vb1);
        acc[mi] = _mm512_dpbusd_epi32(acc[mi], va2, vb2);
      }
    }
  }
  {
    const __m512i correction = _mm512_mullo_epi32(_mm512_set1_epi32(128),
      _mm512_add_epi32(bsum1, bsum2));
    for (mi = 0; mi < M; ++mi) {
      acc[mi] = _mm512_sub_epi32(acc[mi], correction);
      _mm512_storeu_si512((__m512i*)(c + mi * ldc), acc[mi]);
    }
  }
}

#endif /* LIBXS_INTRINSICS_AVX512 && LIBXS_OZAKI_BLOCK_N==16 && LIBXS_OZAKI_BLOCK_K valid */


/**
 * AMX tile GEMM kernels: compute a 16x16 output tile via TDPBSSD.
 * A is loaded as M rows x 64 K-bytes per tile operation.
 * B is pre-packed VNNI: b_tile[16][16] int32 where each int32 packs
 * 4 consecutive K-bytes from one column (same as panel B format, but
 * 64 bytes deep = one full AMX tile-B).
 * A K-tail (K % 64, a multiple of 4) uses a second, shallower tile pair.
 */
#if defined(LIBXS_INTRINSICS_AMX) && 16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N

LIBXS_API_INLINE void internal_libxs_ozaki_amx_tilecfg_init(internal_libxs_ozaki_amx_tilecfg_t* cfg, int m_rows, int k_tail)
{
  memset(cfg, 0, sizeof(*cfg));
  cfg->data[0] = 1; /* palette_id */
  /* tile C: m_rows x 64 colsb (16 int32 columns) */
  *(uint16_t*)(cfg->data + 16 + INTERNAL_OZAKI_AMX_TILE_C * 2) = 64;
  cfg->data[48 + INTERNAL_OZAKI_AMX_TILE_C] = (uint8_t)m_rows;
  /* tile A: m_rows x 64 K-bytes */
  *(uint16_t*)(cfg->data + 16 + INTERNAL_OZAKI_AMX_TILE_A * 2) = 64;
  cfg->data[48 + INTERNAL_OZAKI_AMX_TILE_A] = (uint8_t)m_rows;
  /* tile B: 16 rows (64 K-bytes / 4) x 64 colsb (16 columns, 4 bytes packed) */
  *(uint16_t*)(cfg->data + 16 + INTERNAL_OZAKI_AMX_TILE_B * 2) = 64;
  cfg->data[48 + INTERNAL_OZAKI_AMX_TILE_B] = 16;
  if (0 < k_tail) {
    *(uint16_t*)(cfg->data + 16 + INTERNAL_OZAKI_AMX_TILE_AT * 2) = (uint16_t)k_tail;
    cfg->data[48 + INTERNAL_OZAKI_AMX_TILE_AT] = (uint8_t)m_rows;
    *(uint16_t*)(cfg->data + 16 + INTERNAL_OZAKI_AMX_TILE_BT * 2) = 64;
    cfg->data[48 + INTERNAL_OZAKI_AMX_TILE_BT] = (uint8_t)(k_tail / 4);
  }
}


/** Tile config of the i8 panels: LIBXS_OZAKI_BLOCK_M rows and a K-tail pair of k_tail bytes, loaded once per thread. */
LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512_AMX) void internal_libxs_ozaki_amx_configure(int k_tail)
{
  internal_libxs_ozaki_amx_tilecfg_t cfg;
  internal_libxs_ozaki_amx_tilecfg_init(&cfg, LIBXS_OZAKI_BLOCK_M, k_tail);
  _tile_loadconfig(&cfg);
}


LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512_AMX) void internal_libxs_ozaki_amx_release(void)
{
  _tile_release();
}


/** AMX s8*s8 panel via TDPBSSD: both operands signed, no bias correction; needs internal_libxs_ozaki_amx_configure(K % 64). */
LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512_AMX) void internal_libxs_ozaki_panel_i8_amx(int M, int N, int K,
  const int8_t* a, int lda, const int32_t* b, int ldb, int beta, int32_t* c, int ldc)
{
  const int kfull = K & ~(int)63;
  const int b_stride = (int)ldb * (int)sizeof(int32_t);
  const int c_stride = (int)ldc * (int)sizeof(int32_t);
  int kb;
  LIBXS_ASSERT(LIBXS_OZAKI_BLOCK_M == M && N == LIBXS_OZAKI_BLOCK_N && 0 == (K % 4));
  LIBXS_UNUSED(M);
  LIBXS_UNUSED(N);

  if (0 == beta) _tile_zero(INTERNAL_OZAKI_AMX_TILE_C);
  else _tile_loadd(INTERNAL_OZAKI_AMX_TILE_C, c, c_stride);
  for (kb = 0; kb < kfull; kb += 64) {
    _tile_loadd(INTERNAL_OZAKI_AMX_TILE_A, a + kb, (int)lda);
    _tile_loadd(INTERNAL_OZAKI_AMX_TILE_B, b + (kb / 4) * ldb, b_stride);
    _tile_dpbssd(INTERNAL_OZAKI_AMX_TILE_C, INTERNAL_OZAKI_AMX_TILE_A, INTERNAL_OZAKI_AMX_TILE_B);
  }
  if (kfull < K) {
    _tile_loadd(INTERNAL_OZAKI_AMX_TILE_AT, a + kfull, (int)lda);
    _tile_loadd(INTERNAL_OZAKI_AMX_TILE_BT, b + (kfull / 4) * ldb, b_stride);
    _tile_dpbssd(INTERNAL_OZAKI_AMX_TILE_C, INTERNAL_OZAKI_AMX_TILE_AT, INTERNAL_OZAKI_AMX_TILE_BT);
  }
  _tile_stored(INTERNAL_OZAKI_AMX_TILE_C, c, c_stride);
}


/** Fused AMX s8*s8 panel: C = A1*B1 + A2*B2 via TDPBSSD into one C tile; needs internal_libxs_ozaki_amx_configure(K % 64). */
LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512_AMX) void internal_libxs_ozaki_panel_i8_amx_fused(int M, int N,
  int K, const int8_t* a1, int lda1, const int32_t* b1, int ldb1,
  const int8_t* a2, int lda2, const int32_t* b2, int ldb2,
  int beta, int32_t* c, int ldc)
{
  const int kfull = K & ~(int)63;
  const int b1_stride = (int)ldb1 * (int)sizeof(int32_t);
  const int b2_stride = (int)ldb2 * (int)sizeof(int32_t);
  const int c_stride = (int)ldc * (int)sizeof(int32_t);
  int kb;
  LIBXS_ASSERT(LIBXS_OZAKI_BLOCK_M == M && N == LIBXS_OZAKI_BLOCK_N && 0 == (K % 4));
  LIBXS_UNUSED(M);
  LIBXS_UNUSED(N);

  if (0 == beta) _tile_zero(INTERNAL_OZAKI_AMX_TILE_C);
  else _tile_loadd(INTERNAL_OZAKI_AMX_TILE_C, c, c_stride);
  for (kb = 0; kb < kfull; kb += 64) {
    _tile_loadd(INTERNAL_OZAKI_AMX_TILE_A, a1 + kb, (int)lda1);
    _tile_loadd(INTERNAL_OZAKI_AMX_TILE_B, b1 + (kb / 4) * ldb1, b1_stride);
    _tile_dpbssd(INTERNAL_OZAKI_AMX_TILE_C, INTERNAL_OZAKI_AMX_TILE_A, INTERNAL_OZAKI_AMX_TILE_B);
    _tile_loadd(INTERNAL_OZAKI_AMX_TILE_A, a2 + kb, (int)lda2);
    _tile_loadd(INTERNAL_OZAKI_AMX_TILE_B, b2 + (kb / 4) * ldb2, b2_stride);
    _tile_dpbssd(INTERNAL_OZAKI_AMX_TILE_C, INTERNAL_OZAKI_AMX_TILE_A, INTERNAL_OZAKI_AMX_TILE_B);
  }
  if (kfull < K) {
    _tile_loadd(INTERNAL_OZAKI_AMX_TILE_AT, a1 + kfull, (int)lda1);
    _tile_loadd(INTERNAL_OZAKI_AMX_TILE_BT, b1 + (kfull / 4) * ldb1, b1_stride);
    _tile_dpbssd(INTERNAL_OZAKI_AMX_TILE_C, INTERNAL_OZAKI_AMX_TILE_AT, INTERNAL_OZAKI_AMX_TILE_BT);
    _tile_loadd(INTERNAL_OZAKI_AMX_TILE_AT, a2 + kfull, (int)lda2);
    _tile_loadd(INTERNAL_OZAKI_AMX_TILE_BT, b2 + (kfull / 4) * ldb2, b2_stride);
    _tile_dpbssd(INTERNAL_OZAKI_AMX_TILE_C, INTERNAL_OZAKI_AMX_TILE_AT, INTERNAL_OZAKI_AMX_TILE_BT);
  }
  _tile_stored(INTERNAL_OZAKI_AMX_TILE_C, c, c_stride);
}

#endif /* LIBXS_INTRINSICS_AMX && LIBXS_OZAKI_BLOCK_M==16 && LIBXS_OZAKI_BLOCK_N==16 */


/**
 * LIBXSMM is column-major and sees a tile as C'[LIBXS_OZAKI_BLOCK_N,n] = B'*A': our B is its A operand,
 * which int8 accepts only in VNNI layout (no TRANS_A form), and our A is its B operand as-is.
 */
LIBXS_API_INLINE libxs_gemm_xfn_t internal_libxs_ozaki_xsmm_dispatch(libxs_xgemm_dispatch_t xdispatch,
  int dtype, int n, int k, int lda, unsigned int flags)
{
  libxs_xgemm_shape_t shape;
  shape.m = LIBXS_OZAKI_BLOCK_N;
  shape.n = n;
  shape.k = k;
  shape.lda = LIBXS_OZAKI_BLOCK_N;
  shape.ldb = lda;
  shape.ldc = LIBXS_OZAKI_BLOCK_N;
  shape.a_in_type = shape.b_in_type = dtype;
  shape.out_type = shape.comp_type = INTERNAL_OZAKI_XSMM_I32;
  return xdispatch(shape, INTERNAL_OZAKI_XSMM_VNNI_A | flags, 0 /*no prefetch*/);
}


/** Kernels for M rows of A (row stride lda) and K; nbeta=2 adds the accumulating (beta=1) set. */
LIBXS_API_INLINE int internal_libxs_ozaki_xsmm_init(const internal_libxs_ozaki_call_t* call,
  internal_libxs_ozaki_xsmm_t* xsmm, int dtype, int M, int K, int lda, int nbeta)
{
  int result = EXIT_FAILURE, i;
  memset(xsmm, 0, sizeof(*xsmm));
  xsmm->pf = call->xpf;
  if (NULL != call->xdispatch && 0 < K && 0 < xsmm->pf && 0 == (K % xsmm->pf)) {
    const int medge = M % LIBXS_OZAKI_BLOCK_M;
    result = EXIT_SUCCESS;
    for (i = 0; i < nbeta && EXIT_SUCCESS == result; ++i) {
      const unsigned int flags = (0 == i ? INTERNAL_OZAKI_XSMM_BETA_0 : 0);
      if (LIBXS_OZAKI_BLOCK_M <= M) {
        xsmm->full[i] = internal_libxs_ozaki_xsmm_dispatch(call->xdispatch, dtype, LIBXS_OZAKI_BLOCK_M, K, lda, flags);
        if (NULL == xsmm->full[i]) result = EXIT_FAILURE;
      }
      if (0 != medge) {
        xsmm->edge[i] = internal_libxs_ozaki_xsmm_dispatch(call->xdispatch, dtype, medge, K, lda, flags);
        if (NULL == xsmm->edge[i]) result = EXIT_FAILURE;
      }
    }
  }
  return result;
}


/** Pack B[jblk,K] (row stride ldb) as [K/pf][LIBXS_OZAKI_BLOCK_N][pf]; columns past jblk are zero. */
LIBXS_API_INLINE void internal_libxs_ozaki_xsmm_pack(int pf, const char* b, int ldb, int jblk, int K,
  char* dst)
{
  int nj, kk;
  if (LIBXS_OZAKI_BLOCK_N != jblk) memset(dst, 0, (size_t)K * LIBXS_OZAKI_BLOCK_N);
  for (nj = 0; nj < jblk; ++nj) {
    const char* const row = b + (size_t)nj * ldb;
    for (kk = 0; kk < K; kk += pf) {
      memcpy(dst + ((size_t)(kk / pf) * LIBXS_OZAKI_BLOCK_N + nj) * pf, row + kk, (size_t)pf);
    }
  }
}


/** C'[LIBXS_OZAKI_BLOCK_N,n] (ldc=LIBXS_OZAKI_BLOCK_N) = packed B (see internal_libxs_ozaki_xsmm_pack) times A (K contiguous per row). */
LIBXS_API_INLINE void internal_libxs_ozaki_xsmm_call(libxs_gemm_xfn_t kernel, const void* bp, const void* a, int32_t* c)
{
  libxs_gemm_param_t param;
  memset(&param, 0, sizeof(param));
  param.a[0] = bp;
  param.b[0] = a;
  param.c[0] = c;
  kernel(&param);
}

/* u8*u8 -> s32 GEMM (scalar: Ozaki-2 inlines its vector paths at the call site). */
LIBXS_API_INLINE void internal_libxs_ozaki_gemm_u8u8s32(char transa, char transb, int M, int N, int K,
  const uint8_t* a, int lda, const uint8_t* b, int ldb, int beta, int32_t* c, int ldc)
{
  INTERNAL_OZAKI_GEMM_INT8_BODY(uint8_t, internal_libxs_ozaki_dot_u8_sw)
}

/* s8*s8 -> s32 GEMM: VNNI panels where they apply, the scalar body otherwise. */
LIBXS_API_INLINE void internal_libxs_ozaki_gemm_s8s8s32(int tarch, char transa, char transb, int M, int N, int K,
  const int8_t* a, int lda, const int8_t* b, int ldb, int beta, int32_t* c, int ldc)
{
#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
  if (INTERNAL_OZAKI_VNNI512 && N == LIBXS_OZAKI_BLOCK_N && 0 == (K % LIBXS_OZAKI_BLOCK_K)) {
    int kb;
    for (kb = 0; kb < K; kb += LIBXS_OZAKI_BLOCK_K) {
      LIBXS_ALIGNED(int32_t bp[(LIBXS_OZAKI_BLOCK_K / 4) * LIBXS_OZAKI_BLOCK_N], LIBXS_ALIGNMENT);
      const int b1 = (kb == 0) ? beta : 1;
      internal_libxs_ozaki_reformat_b(b, ldb, kb, bp);
      INTERNAL_OZAKI_DISPATCH_I8(
        internal_libxs_ozaki_panel_i8_bssd(M, N, LIBXS_OZAKI_BLOCK_K, a + kb, lda, bp, LIBXS_OZAKI_BLOCK_N, b1, c, ldc),
        internal_libxs_ozaki_panel_i8_vnni(M, N, LIBXS_OZAKI_BLOCK_K, a + kb, lda, bp, LIBXS_OZAKI_BLOCK_N, b1, c, ldc))
    }
  }
  else
#endif
  {
    LIBXS_UNUSED(tarch);
    INTERNAL_OZAKI_GEMM_INT8_BODY(int8_t, internal_libxs_ozaki_dot_i8_sw)
  }
}

/* Fused s8*s8 -> s32 GEMM: c += A1*B1 + A2*B2 in one kernel call. */
LIBXS_API_INLINE void internal_libxs_ozaki_gemm_s8s8s32_fused(int tarch, int M, int N, int K,
  const int8_t* a1, int lda1, const int8_t* b1, int ldb1,
  const int8_t* a2, int lda2, const int8_t* b2, int ldb2,
  int beta, int32_t* c, int ldc)
{
#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
  if (INTERNAL_OZAKI_VNNI512 && N == LIBXS_OZAKI_BLOCK_N && 0 == (K % LIBXS_OZAKI_BLOCK_K)) {
    int kb;
    for (kb = 0; kb < K; kb += LIBXS_OZAKI_BLOCK_K) {
      LIBXS_ALIGNED(int32_t bp1[(LIBXS_OZAKI_BLOCK_K / 4) * LIBXS_OZAKI_BLOCK_N], LIBXS_ALIGNMENT);
      LIBXS_ALIGNED(int32_t bp2[(LIBXS_OZAKI_BLOCK_K / 4) * LIBXS_OZAKI_BLOCK_N], LIBXS_ALIGNMENT);
      const int bt = (kb == 0) ? beta : 1;
      internal_libxs_ozaki_reformat_b(b1, ldb1, kb, bp1);
      internal_libxs_ozaki_reformat_b(b2, ldb2, kb, bp2);
      INTERNAL_OZAKI_DISPATCH_I8(
        internal_libxs_ozaki_panel_i8_bssd_fused(M, N, LIBXS_OZAKI_BLOCK_K, a1 + kb, lda1, bp1, LIBXS_OZAKI_BLOCK_N,
          a2 + kb, lda2, bp2, LIBXS_OZAKI_BLOCK_N, bt, c, ldc),
        internal_libxs_ozaki_panel_i8_vnni_fused(M, N, LIBXS_OZAKI_BLOCK_K, a1 + kb, lda1, bp1, LIBXS_OZAKI_BLOCK_N,
          a2 + kb, lda2, bp2, LIBXS_OZAKI_BLOCK_N, bt, c, ldc))
    }
  }
  else
#endif
  {
    internal_libxs_ozaki_gemm_s8s8s32(tarch, 'N', 'T', M, N, K, a1, lda1, b1, ldb1, beta, c, ldc);
    internal_libxs_ozaki_gemm_s8s8s32(tarch, 'N', 'T', M, N, K, a2, lda2, b2, ldb2, 1, c, ldc);
  }
}


#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
/* s8*s8 -> s32 GEMM with pre-packed VNNI B (ldb=LIBXS_OZAKI_BLOCK_N). */
LIBXS_API_INLINE void internal_libxs_ozaki_gemm_s8s8s32_packed(int tarch, int M, int K,
  const int8_t* a, int lda, const int32_t* b, int32_t* c, int ldc)
{
# if defined(LIBXS_INTRINSICS_AMX) && 16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N
  /* never by the static target: AMX needs the OS permission that only a runtime request gets */
  if (LIBXS_X86_AVX512_AMX <= tarch && LIBXS_OZAKI_BLOCK_M == M) { /* tiles: internal_libxs_ozaki_amx_configure */
    internal_libxs_ozaki_panel_i8_amx(M, LIBXS_OZAKI_BLOCK_N, K, a, lda, b, LIBXS_OZAKI_BLOCK_N, 0, c, ldc);
  }
  else
# endif
  INTERNAL_OZAKI_DISPATCH_I8(
    internal_libxs_ozaki_panel_i8_bssd(M, LIBXS_OZAKI_BLOCK_N, K, a, lda, b, LIBXS_OZAKI_BLOCK_N, 0, c, ldc),
    internal_libxs_ozaki_panel_i8_vnni(M, LIBXS_OZAKI_BLOCK_N, K, a, lda, b, LIBXS_OZAKI_BLOCK_N, 0, c, ldc))
}
#endif

#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N && (16 == LIBXS_OZAKI_BLOCK_K || 32 == LIBXS_OZAKI_BLOCK_K || 64 == LIBXS_OZAKI_BLOCK_K)
/* Fused s8*s8 -> s32 GEMM with pre-packed VNNI B (ldb=LIBXS_OZAKI_BLOCK_N). */
LIBXS_API_INLINE void internal_libxs_ozaki_gemm_s8s8s32_packed_fused(int tarch, int M, int K,
  const int8_t* a1, int lda1, const int32_t* b1,
  const int8_t* a2, int lda2, const int32_t* b2,
  int32_t* c, int ldc)
{
# if defined(LIBXS_INTRINSICS_AMX) && 16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N
  /* never by the static target: AMX needs the OS permission that only a runtime request gets */
  if (LIBXS_X86_AVX512_AMX <= tarch && LIBXS_OZAKI_BLOCK_M == M) { /* tiles: internal_libxs_ozaki_amx_configure */
    internal_libxs_ozaki_panel_i8_amx_fused(M, LIBXS_OZAKI_BLOCK_N, K, a1, lda1, b1, LIBXS_OZAKI_BLOCK_N, a2, lda2, b2, LIBXS_OZAKI_BLOCK_N, 0, c, ldc);
  }
  else
# endif
  INTERNAL_OZAKI_DISPATCH_I8(
    internal_libxs_ozaki_panel_i8_bssd_fused(M, LIBXS_OZAKI_BLOCK_N, K, a1, lda1, b1, LIBXS_OZAKI_BLOCK_N, a2, lda2, b2, LIBXS_OZAKI_BLOCK_N, 0, c, ldc),
    internal_libxs_ozaki_panel_i8_vnni_fused(M, LIBXS_OZAKI_BLOCK_N, K, a1, lda1, b1, LIBXS_OZAKI_BLOCK_N, a2, lda2, b2, LIBXS_OZAKI_BLOCK_N, 0, c, ldc))
}
#endif


/** Fast modular reduction: x mod internal_libxs_ozaki2_moduli[pidx] (table-indexed wrapper). */
LIBXS_API_INLINE unsigned int internal_libxs_ozaki2_mod(uint32_t x, int pidx)
{
  return libxs_mod_u32(x, internal_libxs_ozaki2_moduli[pidx], internal_libxs_ozaki2_rcp[pidx]);
}


/** Fast 64-bit modular reduction: x mod internal_libxs_ozaki2_moduli[pidx] (table-indexed wrapper). */
LIBXS_API_INLINE unsigned int internal_libxs_ozaki2_mod64(uint64_t x, int pidx)
{
  return libxs_mod_u64(x, internal_libxs_ozaki2_moduli[pidx], internal_libxs_ozaki2_rcp[pidx], internal_libxs_ozaki2_pow18[pidx], internal_libxs_ozaki2_pow36[pidx]);
}


#if defined(LIBXS_INTRINSICS_AVX512)
LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512) void internal_libxs_ozaki2_reduce_avx512(uint64_t mantissa,
  uint8_t residues[INTERNAL_OZAKI2_NMODULI_CAP], int nmoduli)
{
  const __m512i vmoduli = _mm512_setr_epi32((int)internal_libxs_ozaki2_moduli[0], (int)internal_libxs_ozaki2_moduli[1],
    (int)internal_libxs_ozaki2_moduli[2], (int)internal_libxs_ozaki2_moduli[3], (int)internal_libxs_ozaki2_moduli[4], (int)internal_libxs_ozaki2_moduli[5],
    (int)internal_libxs_ozaki2_moduli[6], (int)internal_libxs_ozaki2_moduli[7], (int)internal_libxs_ozaki2_moduli[8], (int)internal_libxs_ozaki2_moduli[9],
    (int)internal_libxs_ozaki2_moduli[10], (int)internal_libxs_ozaki2_moduli[11], (int)internal_libxs_ozaki2_moduli[12], (int)internal_libxs_ozaki2_moduli[13],
    (int)internal_libxs_ozaki2_moduli[14], (int)internal_libxs_ozaki2_moduli[15]);
  const __m512i vrcp = _mm512_loadu_si512((const __m512i*)internal_libxs_ozaki2_rcp);
  const __m512i vpow18 = _mm512_loadu_si512((const __m512i*)internal_libxs_ozaki2_pow18);
  const __m512i vpow36 = _mm512_loadu_si512((const __m512i*)internal_libxs_ozaki2_pow36);
  const __m512i va0 = _mm512_set1_epi32((int)(mantissa & 0x3FFFFU));
  const __m512i va1 = _mm512_set1_epi32((int)((mantissa >> 18) & 0x3FFFFU));
  const __m512i va2 = _mm512_set1_epi32((int)(mantissa >> 36));
  LIBXS_ALIGNED(uint32_t tmp[16], LIBXS_ALIGNMENT);
  __m512i value, quotient, remainder;
  int i;

  value = _mm512_add_epi32(va0, _mm512_add_epi32(_mm512_mullo_epi32(va1, vpow18),
    _mm512_mullo_epi32(va2, vpow36)));
  quotient = libxs_mulhi_epu32(value, vrcp);
  remainder = _mm512_sub_epi32(value, _mm512_mullo_epi32(quotient, vmoduli));
  {
    const __mmask16 ge = _mm512_cmpge_epu32_mask(remainder, vmoduli);
    remainder = _mm512_mask_sub_epi32(remainder, ge, remainder, vmoduli);
  }
  _mm512_store_si512((__m512i*)tmp, remainder);
  for (i = 0; i < nmoduli && i < 16; ++i) residues[i] = (uint8_t)tmp[i];
}
#endif


/**
 * Reduce an aligned mantissa modulo all active moduli.
 * delta = max_exp - element_exp (>= 0); mantissa is right-shifted
 * by delta bits for exponent alignment before reduction.
 */
LIBXS_API_INLINE void internal_libxs_ozaki2_reduce(int tarch, uint64_t mantissa, int delta, uint8_t residues[INTERNAL_OZAKI2_NMODULI_CAP], int nmoduli)
{
  int i = 0;
  nmoduli = LIBXS_CLMP(nmoduli, 0, INTERNAL_OZAKI2_NMODULI_CAP);
  if (delta > 0) {
    if (delta >= 64) mantissa = 0;
    else mantissa >>= delta;
  }
#if defined(LIBXS_INTRINSICS_AVX512)
  if (16 <= nmoduli && LIBXS_X86_AVX512 <= tarch) {
    internal_libxs_ozaki2_reduce_avx512(mantissa, residues, nmoduli);
    i = 16;
  }
#endif
  LIBXS_PRAGMA_LOOP_COUNT(1, INTERNAL_OZAKI2_NMODULI_CAP, INTERNAL_OZAKI2_NMODULI_AVG)
  for (; i < nmoduli; ++i) {
    residues[i] = (uint8_t)internal_libxs_ozaki2_mod64(mantissa, i);
  }
}


LIBXS_API_INLINE unsigned int internal_libxs_ozaki2_mod_l2(uint64_t x, uint32_t m, uint64_t barrett)
{
#if defined(__SIZEOF_INT128__)
  const uint64_t q = (uint64_t)(((__uint128_t)x * barrett) >> 64);
#else
  const uint64_t x_lo = (uint32_t)x, x_hi = x >> 32;
  const uint64_t b_lo = (uint32_t)barrett, b_hi = barrett >> 32;
  const uint64_t q = (x_hi * b_hi) + ((x_hi * b_lo + x_lo * b_hi + ((x_lo * b_lo) >> 32)) >> 32);
#endif
  { uint32_t r = (uint32_t)(x - q * (uint64_t)m);
    return (r >= m) ? (r - m) : r;
  }
}


LIBXS_API_INLINE unsigned int internal_libxs_ozaki2_hier_l1_garner(const unsigned int group_residues[], int g,
  uint8_t garner_inv[INTERNAL_OZAKI2_NMODULI_CAP][INTERNAL_OZAKI2_NMODULI_CAP], int nmoduli)
{
  const int lo = g * INTERNAL_OZAKI2_HIER_GS;
  const int hi = (lo + INTERNAL_OZAKI2_HIER_GS <= nmoduli) ? (lo + INTERNAL_OZAKI2_HIER_GS) : nmoduli;
  const int gsz = hi - lo;
  unsigned int v[INTERNAL_OZAKI2_HIER_GS];
  uint64_t hval = 0;
  int li, lj;

  if (gsz >= 1) {
    for (li = 0; li < gsz; ++li) {
      unsigned int u = group_residues[li];
      const unsigned int pi = internal_libxs_ozaki2_moduli[lo + li];
      for (lj = 0; lj < li; ++lj) {
        unsigned int vj = v[lj];
        if (vj >= pi) vj -= pi;
        if (vj >= pi) vj -= pi;
        { const unsigned int diff = (u >= vj) ? (u - vj) : (pi + u - vj);
          u = internal_libxs_ozaki2_mod(diff * (unsigned int)garner_inv[lo + lj][lo + li], lo + li);
        }
      }
      v[li] = u;
    }

    hval = (uint64_t)v[gsz - 1];
    for (li = gsz - 2; li >= 0; --li) {
      hval = hval * (uint64_t)internal_libxs_ozaki2_moduli[lo + li] + (uint64_t)v[li];
    }
  }
  return (uint32_t)hval;
}


LIBXS_API_INLINE int internal_libxs_ozaki2_hier_l2_garner(const unsigned int gval[], unsigned int d[],
  const uint32_t* l2_garner_inv, const uint32_t* gprod, const uint64_t* l2_barrett, int ngroups)
{
  int i, j, is_negative;

  for (i = 0; i < ngroups; ++i) {
    unsigned int u = gval[i];
    const unsigned int mi = gprod[i];
    for (j = 0; j < i; ++j) {
      unsigned int dj = d[j];
      if (dj >= mi) dj = internal_libxs_ozaki2_mod_l2((uint64_t)dj, mi, l2_barrett[i]);
      { const unsigned int diff = (u >= dj) ? (u - dj) : (mi + u - dj);
        u = internal_libxs_ozaki2_mod_l2((uint64_t)diff * (uint64_t)l2_garner_inv[j * INTERNAL_OZAKI2_HIER_NGROUPS_MAX + i], mi, l2_barrett[i]);
      }
    }
    d[i] = u;
  }

  is_negative = (d[ngroups - 1] >= (gprod[ngroups - 1] + 1) / 2) ? 1 : 0;
  /**
   * Two's-complement the level-2 digits and complete the negation with a +1
   * carry propagated in integer space, so the Horner evaluation already yields
   * the magnitude. Adding the 1 to the reconstructed value in floating point
   * instead would be inexact once the magnitude exceeds 2^53.
   */
  if (0 != is_negative) {
    for (i = 0; i < ngroups; ++i) {
      d[i] = gprod[i] - 1 - d[i];
    }
    for (i = 0; i < ngroups; ++i) {
      if (d[i] + 1 < gprod[i]) {
        ++d[i];
        break;
      }
      d[i] = 0;
    }
  }
  return is_negative;
}


LIBXS_API_INLINE double internal_libxs_ozaki2_hier_horner(const unsigned int d[], const uint32_t* gprod, int ngroups)
{
  const int nsuper = LIBXS_UPDIV(ngroups, INTERNAL_OZAKI2_HIER_L2_HORNER_GROUP);
  double result;
  int sg, i;

  { const int lo = (nsuper - 1) * INTERNAL_OZAKI2_HIER_L2_HORNER_GROUP;
    uint64_t r = (uint64_t)d[ngroups - 1];
    for (i = ngroups - 2; i >= lo; --i) {
      r = r * (uint64_t)gprod[i] + (uint64_t)d[i];
    }
    result = (double)r;
  }

  for (sg = nsuper - 2; sg >= 0; --sg) {
    const int lo = sg * INTERNAL_OZAKI2_HIER_L2_HORNER_GROUP;
    const int hi = lo + INTERNAL_OZAKI2_HIER_L2_HORNER_GROUP - 1;
    uint64_t sgval, sgprod = 1;
    for (i = lo; i <= hi; ++i) sgprod *= (uint64_t)gprod[i];
    sgval = (uint64_t)d[hi];
    for (i = hi - 1; i >= lo; --i) {
      sgval = sgval * (uint64_t)gprod[i] + (uint64_t)d[i];
    }
    result = result * (double)sgprod + (double)sgval;
  }

  return result;
}


/* Residue of batch element bi for modulus p is res[p * ldr + bi] (modulus-major). */
LIBXS_API_INLINE void internal_libxs_ozaki2_reconstruct_batch(const uint8_t* res, size_t ldr,
  uint8_t garner_inv[INTERNAL_OZAKI2_NMODULI_CAP][INTERNAL_OZAKI2_NMODULI_CAP],
  const uint32_t* l2_garner_inv, const uint32_t* gprod, const uint64_t* l2_barrett,
  int nmoduli, int bsz, double result[LIBXS_OZAKI2_BATCH])
{
  const int ngroups = LIBXS_UPDIV(nmoduli, INTERNAL_OZAKI2_HIER_GS);
  int bi, g;

  for (bi = 0; bi < bsz; ++bi) {
    unsigned int gval[INTERNAL_OZAKI2_HIER_NGROUPS_MAX];
    unsigned int d[INTERNAL_OZAKI2_HIER_NGROUPS_MAX];
    int is_negative;
    double r;

    for (g = 0; g < ngroups; ++g) {
      const int lo = g * INTERNAL_OZAKI2_HIER_GS;
      const int hi = (lo + INTERNAL_OZAKI2_HIER_GS <= nmoduli) ? (lo + INTERNAL_OZAKI2_HIER_GS) : nmoduli;
      unsigned int gr[INTERNAL_OZAKI2_HIER_GS];
      int li;
      for (li = 0; li < hi - lo; ++li) gr[li] = res[(size_t)(lo + li) * ldr + bi];
      gval[g] = internal_libxs_ozaki2_hier_l1_garner(gr, g, garner_inv, nmoduli);
    }

    is_negative = internal_libxs_ozaki2_hier_l2_garner(gval, d, l2_garner_inv, gprod, l2_barrett, ngroups);
    r = internal_libxs_ozaki2_hier_horner(d, gprod, ngroups);
    result[bi] = (0 != is_negative) ? -r : r;
  }
}


/**
 * AVX-512 batched CRT reconstruction via Garner's algorithm.
 * Processes LIBXS_OZAKI2_BATCH (= 16) uint32 values in a single __m512i.
 * Uses libxs_mulhi_epu32 and libxs_mod_u32x16 from libxs_utils.h.
 */
#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI2_BATCH

/**
 * AVX-512 hierarchical batched CRT reconstruction.
 * Level 1: vectorized Garner across 16 batch elements per group.
 * Level 2: scalar Garner + Horner per element (only INTERNAL_OZAKI2_HIER_NGROUPS_MAX steps).
 */
LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512) void internal_libxs_ozaki2_reconstruct_batch_avx512(
  const uint8_t* res, size_t ldr,
  uint8_t garner_inv[INTERNAL_OZAKI2_NMODULI_CAP][INTERNAL_OZAKI2_NMODULI_CAP],
  const uint32_t* l2_garner_inv, const uint32_t* gprod, const uint64_t* l2_barrett,
  int nmoduli, int bsz, double result[LIBXS_OZAKI2_BATCH])
{
  const int ngroups = LIBXS_UPDIV(nmoduli, INTERNAL_OZAKI2_HIER_GS);
  const __mmask16 batch = (__mmask16)(LIBXS_OZAKI2_BATCH > bsz ? ((1u << bsz) - 1) : 0xFFFF);
  unsigned int gval_all[LIBXS_OZAKI2_BATCH][INTERNAL_OZAKI2_HIER_NGROUPS_MAX];
  int g, bi;

  for (g = 0; g < ngroups; ++g) {
    const int lo = g * INTERNAL_OZAKI2_HIER_GS;
    const int hi = (lo + INTERNAL_OZAKI2_HIER_GS <= nmoduli) ? (lo + INTERNAL_OZAKI2_HIER_GS) : nmoduli;
    const int gsz = hi - lo;
    unsigned int vt[INTERNAL_OZAKI2_HIER_GS][LIBXS_OZAKI2_BATCH];
    __m512i u_vec;
    int li, lj;

    u_vec = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(batch, res + (size_t)lo * ldr));
    _mm512_storeu_si512((__m512i*)vt[0], u_vec);

    for (li = 1; li < gsz; ++li) {
      const unsigned int pi = internal_libxs_ozaki2_moduli[lo + li];
      const unsigned int rcp_i = internal_libxs_ozaki2_rcp[lo + li];
      const __m512i vpi = _mm512_set1_epi32((int)pi);
      u_vec = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(batch, res + (size_t)(lo + li) * ldr));

      for (lj = 0; lj < li; ++lj) {
        const unsigned int inv_ji = garner_inv[lo + lj][lo + li];
        const __m512i vinv = _mm512_set1_epi32((int)inv_ji);
        __m512i vj_vec = _mm512_loadu_si512((__m512i*)vt[lj]);
        { __mmask16 ge = _mm512_cmpge_epu32_mask(vj_vec, vpi);
          vj_vec = _mm512_mask_sub_epi32(vj_vec, ge, vj_vec, vpi);
          ge = _mm512_cmpge_epu32_mask(vj_vec, vpi);
          vj_vec = _mm512_mask_sub_epi32(vj_vec, ge, vj_vec, vpi);
        }
        { const __mmask16 ge = _mm512_cmpge_epu32_mask(u_vec, vj_vec);
          const __m512i d_pos = _mm512_sub_epi32(u_vec, vj_vec);
          const __m512i d_neg = _mm512_sub_epi32(_mm512_add_epi32(vpi, u_vec), vj_vec);
          __m512i diff_vec = _mm512_mask_blend_epi32(ge, d_neg, d_pos);
          diff_vec = _mm512_mullo_epi32(diff_vec, vinv);
          u_vec = libxs_mod_u32x16(diff_vec, pi, rcp_i);
        }
      }
      _mm512_storeu_si512((__m512i*)vt[li], u_vec);
    }

    { unsigned int hval_arr[LIBXS_OZAKI2_BATCH];
      unsigned int vtmp[LIBXS_OZAKI2_BATCH];
      int k;
      _mm512_storeu_si512((__m512i*)hval_arr, _mm512_loadu_si512((__m512i*)vt[gsz - 1]));
      for (k = gsz - 2; k >= 0; --k) {
        _mm512_storeu_si512((__m512i*)vtmp, _mm512_loadu_si512((__m512i*)vt[k]));
        for (bi = 0; bi < bsz; ++bi) {
          hval_arr[bi] = (uint32_t)((uint64_t)hval_arr[bi] * (uint64_t)internal_libxs_ozaki2_moduli[lo + k] + (uint64_t)vtmp[bi]);
        }
      }
      for (bi = 0; bi < bsz; ++bi) gval_all[bi][g] = hval_arr[bi];
    }
  }

  for (bi = 0; bi < bsz; ++bi) {
    unsigned int d[INTERNAL_OZAKI2_HIER_NGROUPS_MAX];
    const int is_negative = internal_libxs_ozaki2_hier_l2_garner(gval_all[bi], d, l2_garner_inv, gprod, l2_barrett, ngroups);
    const double r = internal_libxs_ozaki2_hier_horner(d, gprod, ngroups);
    result[bi] = (0 != is_negative) ? -r : r;
  }
}

#endif /* LIBXS_INTRINSICS_AVX512 && LIBXS_OZAKI2_BATCH == 16 */


#if defined(INTERNAL_OZAKI2_BUUD)
/** acc[M] += A[M,K] * B'[16,K] via VPDPBUUD: u8*u8 natively, so B needs no bias and A no row-sum. */
LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512_INT8) void internal_libxs_ozaki2_gemm_buud(int M, int K,
  const internal_libxs_ozaki2_res_t* a, int lda, const internal_libxs_ozaki2_res_t* b, int ldb, __m512i acc[LIBXS_OZAKI_BLOCK_M])
{
  const __m512i vidx = INTERNAL_OZAKI_GATHER_VIDX(ldb);
  int kk, mi;
  int bk;
  for (kk = 0; kk < K; kk += LIBXS_OZAKI_BLOCK_K) {
    LIBXS_ALIGNED(int32_t bv[(LIBXS_OZAKI_BLOCK_K / 4) * LIBXS_OZAKI_BLOCK_N], LIBXS_ALIGNMENT);
    INTERNAL_OZAKI_REFORMAT_B_IMPL(vidx, b, kk, LIBXS_OZAKI_BLOCK_N, bv, LIBXS_OZAKI_BLOCK_K);
    for (bk = 0; bk < LIBXS_OZAKI_BLOCK_K; bk += 4) {
      const __m512i vb = _mm512_load_si512((const __m512i*)(bv + (bk >> 2) * LIBXS_OZAKI_BLOCK_N));
      LIBXS_PRAGMA_LOOP_COUNT(1, LIBXS_OZAKI_BLOCK_M, LIBXS_OZAKI_BLOCK_M)
      for (mi = 0; mi < M; ++mi) {
        const __m512i va = _mm512_set1_epi32(*(const int32_t*)(a + (long)mi * lda + kk + bk));
        acc[mi] = _mm512_dpbuud_epi32(acc[mi], va, vb);
      }
    }
  }
}
#endif


#if defined(LIBXS_INTRINSICS_AMX) && defined(LIBXS_INTRINSICS_AVX512) && \
  16 == LIBXS_OZAKI_BLOCK_M && 16 == LIBXS_OZAKI_BLOCK_N
LIBXS_API_INLINE void internal_libxs_ozaki2_amx_tilecfg_init(internal_libxs_ozaki_amx_tilecfg_t* cfg)
{
  int tile;
  memset(cfg, 0, sizeof(*cfg));
  cfg->data[0] = 1;
  for (tile = 0; tile < INTERNAL_OZAKI2_AMX_NACC; ++tile) {
    *(uint16_t*)(cfg->data + 16 + tile * 2) = 64;
    cfg->data[48 + tile] = 16;
  }
  *(uint16_t*)(cfg->data + 16 + 6 * 2) = 64;
  cfg->data[48 + 6] = 16;
  *(uint16_t*)(cfg->data + 16 + 7 * 2) = 64;
  cfg->data[48 + 7] = 16;
}


LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512_AMX) void internal_libxs_ozaki2_amx_configure(void)
{
  internal_libxs_ozaki_amx_tilecfg_t cfg;
  internal_libxs_ozaki2_amx_tilecfg_init(&cfg);
  _tile_loadconfig(&cfg);
}


LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512_AMX) void internal_libxs_ozaki2_amx_release(void)
{
  _tile_release();
}


/** AMX for npanel (1..INTERNAL_OZAKI2_AMX_NACC) adjacent column blocks sharing each A tile. */
LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512_AMX) void internal_libxs_ozaki2_amx_gemm(
  int K, int pidx, int npanel, const internal_libxs_ozaki2_res_t* a, int lda,
  const int32_t* b, int ldb, size_t bpanel_stride,
  uint8_t tile_res[INTERNAL_OZAKI2_AMX_NACC][INTERNAL_OZAKI2_NMODULI_CAP][LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N])
{
  LIBXS_ALIGNED(int32_t partial[INTERNAL_OZAKI2_AMX_NACC][LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N], LIBXS_ALIGNMENT);
  int kb;
  const unsigned int pi = internal_libxs_ozaki2_moduli[pidx];
  const unsigned int rcp_i = internal_libxs_ozaki2_rcp[pidx];
  const __m512i vpi = _mm512_set1_epi32((int)pi);
  int mi, panel;

  LIBXS_ASSERT(0 == (K % 64) && 0 < npanel && INTERNAL_OZAKI2_AMX_NACC >= npanel);
  for (panel = 0; panel < npanel; ++panel) { /* tile numbers must be immediates */
    switch (panel) {
      case 0: _tile_zero(0); break;
      case 1: _tile_zero(1); break;
      case 2: _tile_zero(2); break;
      case 3: _tile_zero(3); break;
      case 4: _tile_zero(4); break;
      default: _tile_zero(5); break;
    }
  }
  for (kb = 0; kb < K; kb += 64) {
    _tile_loadd(6, a + kb, (int)lda);
    for (panel = 0; panel < npanel; ++panel) {
      _tile_loadd(7, b + (size_t)panel * bpanel_stride + (kb / 4) * ldb,
        (int)(ldb * sizeof(int32_t)));
      switch (panel) {
        case 0: _tile_dpbuud(0, 6, 7); break;
        case 1: _tile_dpbuud(1, 6, 7); break;
        case 2: _tile_dpbuud(2, 6, 7); break;
        case 3: _tile_dpbuud(3, 6, 7); break;
        case 4: _tile_dpbuud(4, 6, 7); break;
        default: _tile_dpbuud(5, 6, 7); break;
      }
    }
  }
  for (panel = 0; panel < npanel; ++panel) {
    switch (panel) {
      case 0: _tile_stored(0, partial[0], LIBXS_OZAKI_BLOCK_N * (int)sizeof(int32_t)); break;
      case 1: _tile_stored(1, partial[1], LIBXS_OZAKI_BLOCK_N * (int)sizeof(int32_t)); break;
      case 2: _tile_stored(2, partial[2], LIBXS_OZAKI_BLOCK_N * (int)sizeof(int32_t)); break;
      case 3: _tile_stored(3, partial[3], LIBXS_OZAKI_BLOCK_N * (int)sizeof(int32_t)); break;
      case 4: _tile_stored(4, partial[4], LIBXS_OZAKI_BLOCK_N * (int)sizeof(int32_t)); break;
      default: _tile_stored(5, partial[5], LIBXS_OZAKI_BLOCK_N * (int)sizeof(int32_t)); break;
    }
  }

  for (panel = 0; panel < npanel; ++panel) {
    for (mi = 0; mi < LIBXS_OZAKI_BLOCK_M; ++mi) {
      uint8_t *const row = tile_res[panel][pidx] + mi * LIBXS_OZAKI_BLOCK_N;
      const __m512i vr = libxs_mod_u32x16(_mm512_load_si512((const __m512i*)(partial[panel] + mi * LIBXS_OZAKI_BLOCK_N)), pi, rcp_i);
      __m512i vacc = _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)row)), vr);
      {
        const __mmask16 ge = _mm512_cmpge_epu32_mask(vacc, vpi);
        vacc = _mm512_mask_sub_epi32(vacc, ge, vacc, vpi);
      }
      _mm_storeu_si128((__m128i*)row, _mm512_cvtepi32_epi8(vacc));
    }
  }
}
#endif


#if defined(LIBXS_INTRINSICS_AVX512) && 16 == LIBXS_OZAKI_BLOCK_N
/**
 * Fused GEMM + mod-reduce of a tile (IBLK rows at IB, LIBXS_OZAKI_BLOCK_N columns at JB): VNNI panel per
 * modulus, Barrett reduction of the accumulators in-register, accumulated into tile_res.
 */
LIBXS_API_INLINE LIBXS_INTRINSICS(LIBXS_X86_AVX512) void internal_libxs_ozaki2_tile_vnni512(int tarch, int nmoduli,
  const internal_libxs_ozaki2_res_t* a_res, const internal_libxs_ozaki2_res_t* b_res, int M, int N, int K_grp_pad,
  int ib, int jb, int iblk, int kchunk, const int32_t* a_rowsum,
  int nchunk, uint8_t tile_res[INTERNAL_OZAKI2_NMODULI_CAP][LIBXS_OZAKI_BLOCK_M * LIBXS_OZAKI_BLOCK_N])
{
  int kb, mi;
  int pidx;
  LIBXS_PRAGMA_LOOP_COUNT(1, INTERNAL_OZAKI2_NMODULI_CAP, INTERNAL_OZAKI2_NMODULI_AVG)
  for (pidx = 0; pidx < nmoduli; ++pidx) {
    const unsigned int pi = internal_libxs_ozaki2_moduli[pidx];
    const unsigned int rcp_i = internal_libxs_ozaki2_rcp[pidx];
    const __m512i vpi = _mm512_set1_epi32((int)pi);
    const internal_libxs_ozaki2_res_t* const a_prime = a_res + (long)pidx * M * K_grp_pad + (long)ib * K_grp_pad;
    const internal_libxs_ozaki2_res_t* const b_prime = b_res + (long)pidx * N * K_grp_pad + (long)jb * K_grp_pad;
    for (kb = 0; kb < K_grp_pad; kb += kchunk) {
      const int chunk_k = ((int)kchunk < K_grp_pad - kb) ? (int)kchunk : (K_grp_pad - kb);
      __m512i acc[LIBXS_OZAKI_BLOCK_M];
      int kk;
      int biased = 1; /* VPDPBUSD reads B signed: B is XOR-biased, then corrected by +128*row_sum(A) */
      for (mi = 0; mi < iblk; ++mi) acc[mi] = _mm512_setzero_si512();
#if defined(INTERNAL_OZAKI2_BUUD)
      if (LIBXS_X86_AVX512_INT8 <= tarch) {
        internal_libxs_ozaki2_gemm_buud(iblk, chunk_k, a_prime + kb, K_grp_pad, b_prime + kb, K_grp_pad, acc);
        biased = 0;
      }
      else
#endif
      {
        const __m512i vidx = INTERNAL_OZAKI_GATHER_VIDX(K_grp_pad);
        for (kk = kb; kk - kb < chunk_k; kk += LIBXS_OZAKI_BLOCK_K) {
          LIBXS_ALIGNED(int32_t bv[(LIBXS_OZAKI_BLOCK_K / 4) * LIBXS_OZAKI_BLOCK_N], LIBXS_ALIGNMENT);
          int bk;
          INTERNAL_OZAKI_REFORMAT_B_XOR_IMPL(vidx, b_prime, kk, LIBXS_OZAKI_BLOCK_N, bv, LIBXS_OZAKI_BLOCK_K);
          for (bk = 0; bk < LIBXS_OZAKI_BLOCK_K; bk += 4) {
            const __m512i vb = _mm512_load_si512((__m512i*)(bv + (bk >> 2) * LIBXS_OZAKI_BLOCK_N));
            LIBXS_PRAGMA_LOOP_COUNT(1, LIBXS_OZAKI_BLOCK_M, LIBXS_OZAKI_BLOCK_M)
            for (mi = 0; mi < iblk; ++mi) {
              const __m512i va = _mm512_set1_epi32(*(const int32_t*)(a_prime + (long)mi * K_grp_pad + kk + bk));
              acc[mi] = _mm512_dpbusd_epi32(acc[mi], va, vb);
            }
          }
        }
      }
      for (mi = 0; mi < iblk; ++mi) {
        int32_t asum = 0;
        if (0 != biased) {
          if (NULL != a_rowsum) asum = a_rowsum[((size_t)pidx * M + ib + mi) * nchunk + kb / kchunk];
          else {
            for (kk = kb; kk - kb < chunk_k; ++kk) {
              asum += (int32_t)a_prime[mi * K_grp_pad + kk];
            }
          }
        }
        {
          uint8_t *const row = tile_res[pidx] + mi * LIBXS_OZAKI_BLOCK_N;
          const __m512i vr = libxs_mod_u32x16(_mm512_add_epi32(acc[mi], _mm512_set1_epi32(128 * asum)), pi, rcp_i);
          __m512i vacc = _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)row)), vr);
          {
            const __mmask16 ge = _mm512_cmpge_epu32_mask(vacc, vpi);
            vacc = _mm512_mask_sub_epi32(vacc, ge, vacc, vpi);
          }
          _mm_storeu_si128((__m128i*)row, _mm512_cvtepi32_epi8(vacc));
        }
      }
    }
  }
}
#endif

#endif /*LIBXS_OZAKI_INTERNAL_H*/
