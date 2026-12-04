!=======================================================================!
! Copyright (c) 2009-2026 Hans Pabst                                    !
! Copyright (c) 2009-2026 Intel Corporation                             !
! This file is part of the LIBXS library.                               !
!                                                                       !
! For information on the license, see the LICENSE file.                 !
! Further information: https://github.com/hfp/libxs/                    !
! SPDX-License-Identifier: BSD-3-Clause                                 !
!=======================================================================!

      !> GEMM dispatch with auto-detected backends (MKL JIT, BLAS).
      !> USE LIBXS_JIT instead of LIBXS to get backend-aware
      !> dispatch without explicit function-pointer arguments.
      !> Requires BLAS at link time (dgemm_, sgemm_).
      MODULE LIBXS_JIT
#if defined(__LIBXS) || defined(LIBXS_BUILD)
        INCLUDE 'libxs_spec.fi'

#if defined(__MKL)
! MKL JIT kernel creation and retrieval
        INTERFACE
          FUNCTION mkl_cblas_jit_create_dgemm(jitter,                   &
     &    layout, transa, transb, m, n, k,                              &
     &    alpha, lda, ldb, beta, ldc)                                   &
     &    RESULT(status) BIND(C)
            IMPORT :: C_PTR, C_INT, C_DOUBLE
            INTEGER(C_INT) :: status
            TYPE(C_PTR) :: jitter
            INTEGER(C_INT), VALUE :: layout, transa, transb
            INTEGER(C_INT), VALUE :: m, n, k, lda, ldb, ldc
            REAL(C_DOUBLE), VALUE :: alpha, beta
          END FUNCTION
          FUNCTION mkl_jit_get_dgemm_ptr(jitter)                        &
     &    RESULT(ptr) BIND(C)
            IMPORT :: C_FUNPTR, C_PTR
            TYPE(C_FUNPTR) :: ptr
            TYPE(C_PTR), INTENT(IN), VALUE :: jitter
          END FUNCTION
          FUNCTION mkl_cblas_jit_create_sgemm(jitter,                   &
     &    layout, transa, transb, m, n, k,                              &
     &    alpha, lda, ldb, beta, ldc)                                   &
     &    RESULT(status) BIND(C)
            IMPORT :: C_PTR, C_INT, C_FLOAT
            INTEGER(C_INT) :: status
            TYPE(C_PTR) :: jitter
            INTEGER(C_INT), VALUE :: layout, transa, transb
            INTEGER(C_INT), VALUE :: m, n, k, lda, ldb, ldc
            REAL(C_FLOAT), VALUE :: alpha, beta
          END FUNCTION
          FUNCTION mkl_jit_get_sgemm_ptr(jitter)                        &
     &    RESULT(ptr) BIND(C)
            IMPORT :: C_FUNPTR, C_PTR
            TYPE(C_FUNPTR) :: ptr
            TYPE(C_PTR), INTENT(IN), VALUE :: jitter
          END FUNCTION
          FUNCTION mkl_blas_nthreads()                                  &
     &    RESULT(nthreads) BIND(C, NAME="MKL_Get_Max_Threads")
            IMPORT :: C_INT
            INTEGER(C_INT) :: nthreads
          END FUNCTION
        END INTERFACE
#endif
#if defined(__LIBXSMM)
! LIBXSMM dispatch
        INTERFACE
          FUNCTION libxsmm_dispatch_gemm(shape, flags, prefetch)        &
     &    RESULT(fn) BIND(C)
            IMPORT :: C_FUNPTR, C_INT
            INTEGER(C_INT), INTENT(IN) :: shape(10)
            INTEGER(C_INT), INTENT(IN), VALUE :: flags, prefetch
            TYPE(C_FUNPTR) :: fn
          END FUNCTION
        END INTERFACE
#endif

! BLAS GEMM (dgemm_, sgemm_) including the hidden lengths
        INTERFACE
          SUBROUTINE dgemm_blas(transa, transb, m, n, k,                &
     &    alpha, a, lda, b, ldb, beta, c, ldc,                          &
     &    transa_len, transb_len)                                       &
     &    BIND(C, NAME="dgemm_")
            IMPORT :: C_DOUBLE, C_INT, C_CHAR, C_SIZE_T
            CHARACTER(1, C_CHAR), INTENT(IN) :: transa, transb
            INTEGER(C_INT), INTENT(IN) :: m, n, k, lda, ldb, ldc
            INTEGER(C_SIZE_T), VALUE :: transa_len, transb_len
            REAL(C_DOUBLE), INTENT(IN) :: alpha, beta, a(*), b(*)
            REAL(C_DOUBLE), INTENT(INOUT) :: c(*)
          END SUBROUTINE
          SUBROUTINE sgemm_blas(transa, transb, m, n, k,                &
     &    alpha, a, lda, b, ldb, beta, c, ldc,                          &
     &    transa_len, transb_len)                                       &
     &    BIND(C, NAME="sgemm_")
            IMPORT :: C_FLOAT, C_INT, C_CHAR, C_SIZE_T
            CHARACTER(1, C_CHAR), INTENT(IN) :: transa, transb
            INTEGER(C_INT), INTENT(IN) :: m, n, k, lda, ldb, ldc
            INTEGER(C_SIZE_T), VALUE :: transa_len, transb_len
            REAL(C_FLOAT), INTENT(IN) :: alpha, beta, a(*), b(*)
            REAL(C_FLOAT), INTENT(INOUT) :: c(*)
          END SUBROUTINE
        END INTERFACE

        PUBLIC :: libxs_gemm_dispatch, libxs_gemm_dispatch_ptr
        PUBLIC :: libxs_gemm_backend_kind
        PUBLIC :: libxs_syrk_dispatch
        PUBLIC :: libxs_tas_dispatch
        PUBLIC :: libxs_ozaki_create

        INTERFACE libxs_gemm_dispatch
          MODULE PROCEDURE libxs_gemm_dispatch_cpy_jit
          MODULE PROCEDURE libxs_gemm_dispatch_ptr_jit
        END INTERFACE
        INTERFACE libxs_gemm_dispatch_ptr
          MODULE PROCEDURE libxs_gemm_dispatch_ptr_jit
        END INTERFACE
        INTERFACE libxs_gemm_backend_kind
          MODULE PROCEDURE libxs_gemm_backend_kind_shape_jit
          MODULE PROCEDURE libxs_gemm_backend_kind_any_jit
        END INTERFACE
        INTERFACE libxs_syrk_dispatch
          MODULE PROCEDURE libxs_syrk_dispatch_jit
        END INTERFACE
        INTERFACE libxs_syrk
          MODULE PROCEDURE libxs_syrk_plan
          MODULE PROCEDURE libxs_syr2k_plan
          MODULE PROCEDURE libxs_syrk_direct_jit
          MODULE PROCEDURE libxs_syr2k_direct_jit
        END INTERFACE
        INTERFACE libxs_tas_dispatch
          MODULE PROCEDURE libxs_tas_dispatch_jit
        END INTERFACE
        INTERFACE libxs_ozaki_create
          MODULE PROCEDURE libxs_ozaki_create_jit
        END INTERFACE

      CONTAINS
        INCLUDE 'libxs_procs.fi'

        !> Dispatch a GEMM kernel with auto-detected backends and
        !> return the registry-owned config.
        FUNCTION libxs_gemm_dispatch_ptr_jit(                           &
     &  datatype, transa, transb,                                       &
     &  m, n, k, lda, ldb, ldc, alpha, beta, registry)
          INTEGER(C_INT), INTENT(IN) :: datatype
          CHARACTER(C_CHAR), INTENT(IN), VALUE :: transa, transb
          INTEGER(C_INT), INTENT(IN) :: m, n, k, lda, ldb, ldc
          REAL(C_DOUBLE), INTENT(IN) :: alpha, beta
          TYPE(C_PTR), INTENT(IN), OPTIONAL :: registry
          TYPE(C_PTR) :: libxs_gemm_dispatch_ptr_jit
          TYPE(C_FUNPTR) :: dgemm_fp, sgemm_fp
#if defined(__MKL)
          TYPE(C_FUNPTR) :: jcd_fp, jgd_fp, jcs_fp, jgs_fp, bnt_fp
#endif
#if defined(__LIBXSMM)
          TYPE(C_FUNPTR) :: xdisp_fp
#endif
          dgemm_fp = C_FUNLOC(dgemm_blas)
          sgemm_fp = C_FUNLOC(sgemm_blas)
#if defined(__MKL)
          jcd_fp = C_FUNLOC(mkl_cblas_jit_create_dgemm)
          jgd_fp = C_FUNLOC(mkl_jit_get_dgemm_ptr)
          jcs_fp = C_FUNLOC(mkl_cblas_jit_create_sgemm)
          jgs_fp = C_FUNLOC(mkl_jit_get_sgemm_ptr)
          bnt_fp = C_FUNLOC(mkl_blas_nthreads)
#endif
#if defined(__LIBXSMM)
          xdisp_fp = C_FUNLOC(libxsmm_dispatch_gemm)
#endif
          libxs_gemm_dispatch_ptr_jit = libxs_gemm_dispatch_ptr_base(   &
     &      datatype, transa, transb,                                   &
     &      m, n, k, lda, ldb, ldc, alpha, beta,                        &
#if defined(__MKL)
     &      jit_create_dgemm=jcd_fp,                                    &
     &      jit_get_dgemm=jgd_fp,                                       &
     &      jit_create_sgemm=jcs_fp,                                    &
     &      jit_get_sgemm=jgs_fp,                                       &
     &      blas_nthreads=bnt_fp,                                       &
#endif
#if defined(__LIBXSMM)
     &      xgemm_dispatch=xdisp_fp,                                    &
#endif
     &      dgemm_blas=dgemm_fp,                                        &
     &      sgemm_blas=sgemm_fp,                                        &
     &      registry=registry)
        END FUNCTION

        !> Kind of kernel (LIBXS_GEMM_KIND_*) for the shape given the
        !> auto-detected backends, without generating a kernel.
        FUNCTION libxs_gemm_backend_kind_shape_jit(                     &
     &  datatype, transa, transb,                                       &
     &  m, n, k, lda, ldb, ldc, alpha, beta)
          INTEGER(C_INT), INTENT(IN) :: datatype
          CHARACTER(C_CHAR), INTENT(IN), VALUE :: transa, transb
          INTEGER(C_INT), INTENT(IN) :: m, n, k, lda, ldb, ldc
          REAL(C_DOUBLE), INTENT(IN) :: alpha, beta
          INTEGER(C_INT) :: libxs_gemm_backend_kind_shape_jit
          TYPE(C_FUNPTR) :: dgemm_fp, sgemm_fp
#if defined(__MKL)
          TYPE(C_FUNPTR) :: jcd_fp, jgd_fp, jcs_fp, jgs_fp, bnt_fp
#endif
#if defined(__LIBXSMM)
          TYPE(C_FUNPTR) :: xdisp_fp
#endif
          dgemm_fp = C_FUNLOC(dgemm_blas)
          sgemm_fp = C_FUNLOC(sgemm_blas)
#if defined(__MKL)
          jcd_fp = C_FUNLOC(mkl_cblas_jit_create_dgemm)
          jgd_fp = C_FUNLOC(mkl_jit_get_dgemm_ptr)
          jcs_fp = C_FUNLOC(mkl_cblas_jit_create_sgemm)
          jgs_fp = C_FUNLOC(mkl_jit_get_sgemm_ptr)
          bnt_fp = C_FUNLOC(mkl_blas_nthreads)
#endif
#if defined(__LIBXSMM)
          xdisp_fp = C_FUNLOC(libxsmm_dispatch_gemm)
#endif
          libxs_gemm_backend_kind_shape_jit =                           &
     &      libxs_gemm_backend_kind_shape(                              &
     &      datatype, transa, transb,                                   &
     &      m, n, k, lda, ldb, ldc, alpha, beta,                        &
#if defined(__MKL)
     &      jit_create_dgemm=jcd_fp,                                    &
     &      jit_get_dgemm=jgd_fp,                                       &
     &      jit_create_sgemm=jcs_fp,                                    &
     &      jit_get_sgemm=jgs_fp,                                       &
     &      blas_nthreads=bnt_fp,                                       &
#endif
#if defined(__LIBXSMM)
     &      xgemm_dispatch=xdisp_fp,                                    &
#endif
     &      dgemm_blas=dgemm_fp,                                        &
     &      sgemm_blas=sgemm_fp)
        END FUNCTION

        !> Best kind of kernel (LIBXS_GEMM_KIND_*) any shape receives
        !> given the auto-detected backends.
        FUNCTION libxs_gemm_backend_kind_any_jit()
          INTEGER(C_INT) :: libxs_gemm_backend_kind_any_jit
          TYPE(C_FUNPTR) :: dgemm_fp, sgemm_fp
#if defined(__MKL)
          TYPE(C_FUNPTR) :: jcd_fp, jgd_fp, jcs_fp, jgs_fp, bnt_fp
#endif
#if defined(__LIBXSMM)
          TYPE(C_FUNPTR) :: xdisp_fp
#endif
          dgemm_fp = C_FUNLOC(dgemm_blas)
          sgemm_fp = C_FUNLOC(sgemm_blas)
#if defined(__MKL)
          jcd_fp = C_FUNLOC(mkl_cblas_jit_create_dgemm)
          jgd_fp = C_FUNLOC(mkl_jit_get_dgemm_ptr)
          jcs_fp = C_FUNLOC(mkl_cblas_jit_create_sgemm)
          jgs_fp = C_FUNLOC(mkl_jit_get_sgemm_ptr)
          bnt_fp = C_FUNLOC(mkl_blas_nthreads)
#endif
#if defined(__LIBXSMM)
          xdisp_fp = C_FUNLOC(libxsmm_dispatch_gemm)
#endif
          libxs_gemm_backend_kind_any_jit =                             &
     &      libxs_gemm_backend_kind_any(                                &
#if defined(__MKL)
     &      jit_create_dgemm=jcd_fp,                                    &
     &      jit_get_dgemm=jgd_fp,                                       &
     &      jit_create_sgemm=jcs_fp,                                    &
     &      jit_get_sgemm=jgs_fp,                                       &
     &      blas_nthreads=bnt_fp,                                       &
#endif
#if defined(__LIBXSMM)
     &      xgemm_dispatch=xdisp_fp,                                    &
#endif
     &      dgemm_blas=dgemm_fp,                                        &
     &      sgemm_blas=sgemm_fp)
        END FUNCTION

        !> Dispatch a GEMM kernel with auto-detected backends.
        FUNCTION libxs_gemm_dispatch_cpy_jit(                           &
     &  config, datatype, transa, transb,                               &
     &  m, n, k, lda, ldb, ldc, alpha, beta, registry)
          TYPE(libxs_gemm_config_t), INTENT(INOUT) :: config
          INTEGER(C_INT), INTENT(IN) :: datatype
          CHARACTER(C_CHAR), INTENT(IN), VALUE :: transa, transb
          INTEGER(C_INT), INTENT(IN) :: m, n, k, lda, ldb, ldc
          REAL(C_DOUBLE), INTENT(IN) :: alpha, beta
          TYPE(C_PTR), INTENT(IN), OPTIONAL :: registry
          INTEGER(C_INT) :: libxs_gemm_dispatch_cpy_jit
          TYPE(C_FUNPTR) :: dgemm_fp, sgemm_fp
#if defined(__MKL)
          TYPE(C_FUNPTR) :: jcd_fp, jgd_fp, jcs_fp, jgs_fp, bnt_fp
#endif
#if defined(__LIBXSMM)
          TYPE(C_FUNPTR) :: xdisp_fp
#endif
          dgemm_fp = C_FUNLOC(dgemm_blas)
          sgemm_fp = C_FUNLOC(sgemm_blas)
#if defined(__MKL)
          jcd_fp = C_FUNLOC(mkl_cblas_jit_create_dgemm)
          jgd_fp = C_FUNLOC(mkl_jit_get_dgemm_ptr)
          jcs_fp = C_FUNLOC(mkl_cblas_jit_create_sgemm)
          jgs_fp = C_FUNLOC(mkl_jit_get_sgemm_ptr)
          bnt_fp = C_FUNLOC(mkl_blas_nthreads)
#endif
#if defined(__LIBXSMM)
          xdisp_fp = C_FUNLOC(libxsmm_dispatch_gemm)
#endif
          libxs_gemm_dispatch_cpy_jit = libxs_gemm_dispatch_base(       &
     &      config, datatype, transa, transb,                           &
     &      m, n, k, lda, ldb, ldc, alpha, beta,                        &
#if defined(__MKL)
     &      jit_create_dgemm=jcd_fp,                                    &
     &      jit_get_dgemm=jgd_fp,                                       &
     &      jit_create_sgemm=jcs_fp,                                    &
     &      jit_get_sgemm=jgs_fp,                                       &
     &      blas_nthreads=bnt_fp,                                       &
#endif
#if defined(__LIBXSMM)
     &      xgemm_dispatch=xdisp_fp,                                    &
#endif
     &      dgemm_blas=dgemm_fp,                                        &
     &      sgemm_blas=sgemm_fp,                                        &
     &      registry=registry)
        END FUNCTION

        !> Plan SYRK/SYR2K (see libxs_syrk_dispatch_base) with the BLAS
        !> linked in, and auto-detected backends.
        FUNCTION libxs_syrk_dispatch_jit(plan, datatype, uplo, trans,   &
     &  n, k, lda, ldb, ldc, dist, device, registry)
          TYPE(libxs_syrk_t), INTENT(INOUT) :: plan
          INTEGER(C_INT), INTENT(IN) :: datatype, n, k
          CHARACTER(C_CHAR), INTENT(IN), VALUE :: uplo, trans
          INTEGER(C_INT), INTENT(IN) :: lda, ldb, ldc
          TYPE(libxs_pdist_t), INTENT(IN), OPTIONAL, TARGET :: dist
          TYPE(libxs_syrk_device_t), INTENT(IN), OPTIONAL, TARGET ::    &
     &      device
          TYPE(C_PTR), INTENT(IN), OPTIONAL :: registry
          INTEGER(C_INT) :: libxs_syrk_dispatch_jit
          TYPE(C_FUNPTR) :: dgemm_fp, sgemm_fp
#if defined(__MKL)
          TYPE(C_FUNPTR) :: jcd_fp, jgd_fp, jcs_fp, jgs_fp, bnt_fp
#endif
#if defined(__LIBXSMM)
          TYPE(C_FUNPTR) :: xdisp_fp
#endif
          dgemm_fp = C_FUNLOC(dgemm_blas)
          sgemm_fp = C_FUNLOC(sgemm_blas)
#if defined(__MKL)
          jcd_fp = C_FUNLOC(mkl_cblas_jit_create_dgemm)
          jgd_fp = C_FUNLOC(mkl_jit_get_dgemm_ptr)
          jcs_fp = C_FUNLOC(mkl_cblas_jit_create_sgemm)
          jgs_fp = C_FUNLOC(mkl_jit_get_sgemm_ptr)
          bnt_fp = C_FUNLOC(mkl_blas_nthreads)
#endif
#if defined(__LIBXSMM)
          xdisp_fp = C_FUNLOC(libxsmm_dispatch_gemm)
#endif
          libxs_syrk_dispatch_jit = libxs_syrk_dispatch_base(plan,      &
     &      datatype, uplo, trans, n, k, lda, ldb, ldc, dist, device,   &
#if defined(__MKL)
     &      jit_create_dgemm=jcd_fp,                                    &
     &      jit_get_dgemm=jgd_fp,                                       &
     &      jit_create_sgemm=jcs_fp,                                    &
     &      jit_get_sgemm=jgs_fp,                                       &
     &      blas_nthreads=bnt_fp,                                       &
#endif
#if defined(__LIBXSMM)
     &      xgemm_dispatch=xdisp_fp,                                    &
#endif
     &      dgemm_blas=dgemm_fp,                                        &
     &      sgemm_blas=sgemm_fp,                                        &
     &      registry=registry)
        END FUNCTION

        !> SYRK in one step, the arguments in the order of BLAS.
        SUBROUTINE libxs_syrk_direct_jit(datatype, uplo, trans,         &
     &  n, k, alpha, a, lda, beta, c, ldc, info)
          INTEGER(C_INT), INTENT(IN) :: datatype, n, k, lda, ldc
          CHARACTER(C_CHAR), INTENT(IN), VALUE :: uplo, trans
          REAL(C_DOUBLE), INTENT(IN), VALUE :: alpha, beta
          TYPE(C_PTR), INTENT(IN), VALUE :: a
          TYPE(C_PTR), VALUE :: c
          INTEGER(C_INT), INTENT(OUT), OPTIONAL :: info
          TYPE(libxs_syrk_t) :: plan
          IF (0 .NE. libxs_syrk_dispatch_jit(plan, datatype,            &
     &      uplo, trans, n, k, lda, 0_C_INT, ldc)) THEN
            CALL internal_syrk_run(plan,                                &
     &        alpha, a, C_NULL_PTR, beta, c, info)
          ELSE
            CALL internal_syrk_status(1_C_INT, info)
          END IF
        END SUBROUTINE

        !> SYR2K in one step, the arguments in the order of BLAS.
        SUBROUTINE libxs_syr2k_direct_jit(datatype, uplo, trans,        &
     &  n, k, alpha, a, lda, b, ldb, beta, c, ldc, info)
          INTEGER(C_INT), INTENT(IN) :: datatype, n, k, lda, ldb, ldc
          CHARACTER(C_CHAR), INTENT(IN), VALUE :: uplo, trans
          REAL(C_DOUBLE), INTENT(IN), VALUE :: alpha, beta
          TYPE(C_PTR), INTENT(IN), VALUE :: a, b
          TYPE(C_PTR), VALUE :: c
          INTEGER(C_INT), INTENT(OUT), OPTIONAL :: info
          TYPE(libxs_syrk_t) :: plan
          ! ldb=0 would select SYRK, BLAS however demands at least one
          IF (0 .LT. ldb) THEN
            IF (0 .NE. libxs_syrk_dispatch_jit(plan, datatype,          &
     &        uplo, trans, n, k, lda, ldb, ldc)) THEN
              CALL internal_syrk_run(plan, alpha, a, b, beta, c, info)
            ELSE
              CALL internal_syrk_status(1_C_INT, info)
            END IF
          ELSE
            CALL internal_syrk_status(1_C_INT, info)
          END IF
        END SUBROUTINE

        !> Plan a tall-and-skinny GEMM with auto-detected backends.
        FUNCTION libxs_tas_dispatch_jit(plan, datatype,                 &
     &  transa, transb, m, n, k, lda, ldb, ldc, alpha, beta, panel,     &
     &  registry)
          TYPE(libxs_tas_t), INTENT(INOUT) :: plan
          INTEGER(C_INT), INTENT(IN) :: datatype
          CHARACTER(C_CHAR), INTENT(IN), VALUE :: transa, transb
          INTEGER(C_INT), INTENT(IN) :: m, n, k, lda, ldb, ldc
          REAL(C_DOUBLE), INTENT(IN) :: alpha, beta
          INTEGER(C_INT), INTENT(IN), OPTIONAL :: panel
          TYPE(C_PTR), INTENT(IN), OPTIONAL :: registry
          INTEGER(C_INT) :: libxs_tas_dispatch_jit
          TYPE(C_FUNPTR) :: dgemm_fp, sgemm_fp
#if defined(__MKL)
          TYPE(C_FUNPTR) :: jcd_fp, jgd_fp, jcs_fp, jgs_fp, bnt_fp
#endif
#if defined(__LIBXSMM)
          TYPE(C_FUNPTR) :: xdisp_fp
#endif
          dgemm_fp = C_FUNLOC(dgemm_blas)
          sgemm_fp = C_FUNLOC(sgemm_blas)
#if defined(__MKL)
          jcd_fp = C_FUNLOC(mkl_cblas_jit_create_dgemm)
          jgd_fp = C_FUNLOC(mkl_jit_get_dgemm_ptr)
          jcs_fp = C_FUNLOC(mkl_cblas_jit_create_sgemm)
          jgs_fp = C_FUNLOC(mkl_jit_get_sgemm_ptr)
          bnt_fp = C_FUNLOC(mkl_blas_nthreads)
#endif
#if defined(__LIBXSMM)
          xdisp_fp = C_FUNLOC(libxsmm_dispatch_gemm)
#endif
          libxs_tas_dispatch_jit = libxs_tas_dispatch_base(plan,        &
     &      datatype, transa, transb, m, n, k, lda, ldb, ldc,           &
     &      alpha, beta, panel=panel,                                   &
#if defined(__MKL)
     &      jit_create_dgemm=jcd_fp,                                    &
     &      jit_get_dgemm=jgd_fp,                                       &
     &      jit_create_sgemm=jcs_fp,                                    &
     &      jit_get_sgemm=jgs_fp,                                       &
     &      blas_nthreads=bnt_fp,                                       &
#endif
#if defined(__LIBXSMM)
     &      xgemm_dispatch=xdisp_fp,                                    &
#endif
     &      dgemm_blas=dgemm_fp,                                        &
     &      sgemm_blas=sgemm_fp,                                        &
     &      registry=registry)
        END FUNCTION

        !> Create a handle of emulated GEMMs with LIBXSMM's integer
        !> kernels if built with LIBXSMM (see libxs_ozaki_create_base).
        FUNCTION libxs_ozaki_create_jit(config, device)
          TYPE(libxs_ozaki_config_t), INTENT(IN), OPTIONAL :: config
          TYPE(libxs_ozaki_device_t), INTENT(IN), OPTIONAL :: device
          TYPE(C_PTR) :: libxs_ozaki_create_jit
#if defined(__LIBXSMM)
          TYPE(C_FUNPTR) :: xdisp_fp
          ! C_FUNLOC as an argument gives a text relocation (-fPIC)
          xdisp_fp = C_FUNLOC(libxsmm_dispatch_gemm)
          libxs_ozaki_create_jit = libxs_ozaki_create_base(config,      &
     &      device, xgemm_dispatch=xdisp_fp)
#else
          libxs_ozaki_create_jit = libxs_ozaki_create_base(config,      &
     &      device)
#endif
        END FUNCTION
#else
! Fallback: BLAS-only (no LIBXS library required)
        USE, INTRINSIC :: ISO_C_BINDING, ONLY:                          &
     &    C_DOUBLE, C_FLOAT, C_INT, C_SIZE_T,                           &
     &    C_CHAR, C_NULL_CHAR, C_PTR, C_NULL_PTR,                       &
     &    C_FUNPTR, C_NULL_FUNPTR,                                      &
     &    C_F_POINTER, C_ASSOCIATED, C_LOC
        IMPLICIT NONE
        PRIVATE

        INTEGER(C_INT), PARAMETER, PUBLIC ::                            &
     &    LIBXS_DATATYPE_F64 = IOR(0, ISHFT(8, 4)),                     &
     &    LIBXS_DATATYPE_F32 = IOR(1, ISHFT(4, 4))

        TYPE, PUBLIC, BIND(C) :: libxs_gemm_shape_t
          INTEGER(C_INT) :: datatype = 0
          CHARACTER(C_CHAR) :: transa = C_NULL_CHAR
          CHARACTER(C_CHAR) :: transb = C_NULL_CHAR
          INTEGER(C_INT) :: m = 0, n = 0, k = 0
          INTEGER(C_INT) :: lda = 0, ldb = 0, ldc = 0
          REAL(C_DOUBLE) :: alpha = 0, beta = 0
        END TYPE

        TYPE, PUBLIC, BIND(C) :: libxs_gemm_config_t
          TYPE(C_FUNPTR) :: dgemm_blas = C_NULL_FUNPTR
          TYPE(C_FUNPTR) :: sgemm_blas = C_NULL_FUNPTR
          TYPE(C_FUNPTR) :: dgemm_jit = C_NULL_FUNPTR
          TYPE(C_FUNPTR) :: sgemm_jit = C_NULL_FUNPTR
          TYPE(C_FUNPTR) :: xgemm = C_NULL_FUNPTR
          TYPE(C_PTR) :: jitter = C_NULL_PTR
          INTEGER(C_INT) :: flags = 0
          INTEGER(C_INT) :: warmup = 0
          TYPE(libxs_gemm_shape_t) :: shape
        END TYPE

        TYPE, PUBLIC, BIND(C) :: libxs_tas_t
          TYPE(libxs_gemm_shape_t) :: shape
          TYPE(libxs_gemm_config_t) :: panel, rest
          INTEGER(C_INT) :: stride_a = 0, stride_b = 0, stride_c = 0
          INTEGER(C_SIZE_T) :: rest_a = 0, rest_b = 0, rest_c = 0
          INTEGER(C_INT) :: npanels = 0, nscratch = 0
          CHARACTER(C_CHAR) :: dim = C_NULL_CHAR
          TYPE(C_PTR) :: scratch = C_NULL_PTR
        END TYPE

        INTERFACE libxs_gemm_call
          MODULE PROCEDURE libxs_gemm_call_config
          MODULE PROCEDURE libxs_gemm_call_direct
        END INTERFACE

        INTERFACE libxs_tas
          MODULE PROCEDURE libxs_tas_plan
          MODULE PROCEDURE libxs_tas_direct
        END INTERFACE

        INTERFACE libxs_syrk
          MODULE PROCEDURE libxs_syrk_direct
          MODULE PROCEDURE libxs_syr2k_direct
        END INTERFACE

        PUBLIC :: libxs_init, libxs_finalize
        PUBLIC :: libxs_gemm_dispatch
        PUBLIC :: libxs_gemm_call
        PUBLIC :: libxs_syrk
        PUBLIC :: libxs_tas_dispatch, libxs_tas, libxs_tas_task
        PUBLIC :: libxs_tas_ntasks, libxs_tas_release
        PUBLIC :: C_INT, C_DOUBLE, C_LOC

      CONTAINS
        SUBROUTINE libxs_init()
        END SUBROUTINE

        SUBROUTINE libxs_finalize()
        END SUBROUTINE

        FUNCTION libxs_gemm_dispatch(config,                            &
     &  datatype, transa, transb,                                       &
     &  m, n, k, lda, ldb, ldc, alpha, beta, registry)
          TYPE(libxs_gemm_config_t), INTENT(INOUT) :: config
          INTEGER(C_INT), INTENT(IN) :: datatype
          CHARACTER, INTENT(IN), VALUE :: transa, transb
          INTEGER(C_INT), INTENT(IN) :: m, n, k, lda, ldb, ldc
          REAL(C_DOUBLE), INTENT(IN) :: alpha, beta
          TYPE(C_PTR), INTENT(IN), OPTIONAL :: registry
          INTEGER(C_INT) :: libxs_gemm_dispatch
          config%shape%datatype = datatype
          config%shape%transa = transa
          config%shape%transb = transb
          config%shape%m = m; config%shape%n = n; config%shape%k = k
          config%shape%lda = lda
          config%shape%ldb = ldb
          config%shape%ldc = ldc
          config%shape%alpha = alpha; config%shape%beta = beta
          libxs_gemm_dispatch = 1
        END FUNCTION

        SUBROUTINE libxs_gemm_call_config(config, a, b, c)
          TYPE(libxs_gemm_config_t), INTENT(IN) :: config
          TYPE(C_PTR), INTENT(IN), VALUE :: a, b
          TYPE(C_PTR), VALUE :: c
          REAL(C_DOUBLE), POINTER :: pa(:), pb(:), pc(:)
          CALL C_F_POINTER(a, pa,                                       &
     &      [config%shape%lda * config%shape%k])
          CALL C_F_POINTER(b, pb,                                       &
     &      [config%shape%ldb * config%shape%k])
          CALL C_F_POINTER(c, pc,                                       &
     &      [config%shape%ldc * config%shape%n])
          CALL DGEMM(config%shape%transa, config%shape%transb,          &
     &      config%shape%m, config%shape%n, config%shape%k,             &
     &      config%shape%alpha, pa, config%shape%lda,                   &
     &      pb, config%shape%ldb,                                       &
     &      config%shape%beta, pc, config%shape%ldc)
        END SUBROUTINE

        SUBROUTINE libxs_gemm_call_direct(datatype,                     &
     &  transa, transb, m, n, k, lda, ldb, ldc,                         &
     &  alpha, beta, a, b, c)
          INTEGER(C_INT), INTENT(IN) :: datatype
          CHARACTER, INTENT(IN), VALUE :: transa, transb
          INTEGER(C_INT), INTENT(IN) :: m, n, k, lda, ldb, ldc
          REAL(C_DOUBLE), INTENT(IN) :: alpha, beta
          TYPE(C_PTR), INTENT(IN), VALUE :: a, b
          TYPE(C_PTR), VALUE :: c
          REAL(C_DOUBLE), POINTER :: pa(:), pb(:), pc(:)
          CALL C_F_POINTER(a, pa, [lda * k])
          CALL C_F_POINTER(b, pb, [ldb * k])
          CALL C_F_POINTER(c, pc, [ldc * n])
          CALL DGEMM(transa, transb, m, n, k,                           &
     &      alpha, pa, lda, pb, ldb, beta, pc, ldc)
        END SUBROUTINE

        ! elements an operand spans
        FUNCTION internal_syrk_extent(trans, n, k, ld)
          CHARACTER, INTENT(IN) :: trans
          INTEGER(C_INT), INTENT(IN) :: n, k, ld
          INTEGER :: internal_syrk_extent
          IF ('N' .EQ. trans .OR. 'n' .EQ. trans) THEN
            internal_syrk_extent = ld * k
          ELSE; internal_syrk_extent = ld * n; END IF
        END FUNCTION

        SUBROUTINE libxs_syrk_direct(datatype, uplo, trans,             &
     &  n, k, alpha, a, lda, beta, c, ldc, info)
          INTEGER(C_INT), INTENT(IN) :: datatype, n, k, lda, ldc
          CHARACTER, INTENT(IN), VALUE :: uplo, trans
          REAL(C_DOUBLE), INTENT(IN), VALUE :: alpha, beta
          TYPE(C_PTR), INTENT(IN), VALUE :: a
          TYPE(C_PTR), VALUE :: c
          INTEGER(C_INT), INTENT(OUT), OPTIONAL :: info
          REAL(C_DOUBLE), POINTER :: da(:), dc(:)
          REAL(C_FLOAT), POINTER :: sa(:), sc(:)
          INTEGER :: na
          na = internal_syrk_extent(trans, n, k, lda)
          IF (LIBXS_DATATYPE_F32 .EQ. datatype) THEN
            CALL C_F_POINTER(a, sa, [na])
            CALL C_F_POINTER(c, sc, [ldc * n])
            CALL SSYRK(uplo, trans, n, k, REAL(alpha, C_FLOAT),         &
     &        sa, lda, REAL(beta, C_FLOAT), sc, ldc)
          ELSE
            CALL C_F_POINTER(a, da, [na])
            CALL C_F_POINTER(c, dc, [ldc * n])
            CALL DSYRK(uplo, trans, n, k,                               &
     &        alpha, da, lda, beta, dc, ldc)
          END IF
          IF (PRESENT(info)) info = 0
        END SUBROUTINE

        SUBROUTINE libxs_syr2k_direct(datatype, uplo, trans,            &
     &  n, k, alpha, a, lda, b, ldb, beta, c, ldc, info)
          INTEGER(C_INT), INTENT(IN) :: datatype, n, k, lda, ldb, ldc
          CHARACTER, INTENT(IN), VALUE :: uplo, trans
          REAL(C_DOUBLE), INTENT(IN), VALUE :: alpha, beta
          TYPE(C_PTR), INTENT(IN), VALUE :: a, b
          TYPE(C_PTR), VALUE :: c
          INTEGER(C_INT), INTENT(OUT), OPTIONAL :: info
          REAL(C_DOUBLE), POINTER :: da(:), db(:), dc(:)
          REAL(C_FLOAT), POINTER :: sa(:), sb(:), sc(:)
          INTEGER :: na, nb
          na = internal_syrk_extent(trans, n, k, lda)
          nb = internal_syrk_extent(trans, n, k, ldb)
          IF (LIBXS_DATATYPE_F32 .EQ. datatype) THEN
            CALL C_F_POINTER(a, sa, [na])
            CALL C_F_POINTER(b, sb, [nb])
            CALL C_F_POINTER(c, sc, [ldc * n])
            CALL SSYR2K(uplo, trans, n, k, REAL(alpha, C_FLOAT),        &
     &        sa, lda, sb, ldb, REAL(beta, C_FLOAT), sc, ldc)
          ELSE
            CALL C_F_POINTER(a, da, [na])
            CALL C_F_POINTER(b, db, [nb])
            CALL C_F_POINTER(c, dc, [ldc * n])
            CALL DSYR2K(uplo, trans, n, k,                              &
     &        alpha, da, lda, db, ldb, beta, dc, ldc)
          END IF
          IF (PRESENT(info)) info = 0
        END SUBROUTINE

        ! the whole GEMM of a plan, i.e., one BLAS call
        SUBROUTINE internal_tas_blas(s, a, b, c)
          TYPE(libxs_gemm_shape_t), INTENT(IN) :: s
          TYPE(C_PTR), INTENT(IN), VALUE :: a, b
          TYPE(C_PTR), VALUE :: c
          REAL(C_DOUBLE), POINTER :: da(:), db(:), dc(:)
          REAL(C_FLOAT), POINTER :: sa(:), sb(:), sc(:)
          INTEGER :: na, nb
          IF ('N' .EQ. s%transa .OR. 'n' .EQ. s%transa) THEN
            na = s%lda * s%k
          ELSE; na = s%lda * s%m; END IF
          IF ('N' .EQ. s%transb .OR. 'n' .EQ. s%transb) THEN
            nb = s%ldb * s%n
          ELSE; nb = s%ldb * s%k; END IF
          IF (LIBXS_DATATYPE_F32 .EQ. s%datatype) THEN
            CALL C_F_POINTER(a, sa, [na])
            CALL C_F_POINTER(b, sb, [nb])
            CALL C_F_POINTER(c, sc, [s%ldc * s%n])
            CALL SGEMM(s%transa, s%transb, s%m, s%n, s%k,               &
     &        REAL(s%alpha, C_FLOAT), sa, s%lda, sb, s%ldb,             &
     &        REAL(s%beta, C_FLOAT), sc, s%ldc)
          ELSE
            CALL C_F_POINTER(a, da, [na])
            CALL C_F_POINTER(b, db, [nb])
            CALL C_F_POINTER(c, dc, [s%ldc * s%n])
            CALL DGEMM(s%transa, s%transb, s%m, s%n, s%k,               &
     &        s%alpha, da, s%lda, db, s%ldb, s%beta, dc, s%ldc)
          END IF
        END SUBROUTINE

        ! without LIBXS, a plan is one call of the whole GEMM
        FUNCTION libxs_tas_dispatch(plan, datatype,                     &
     &  transa, transb, m, n, k, lda, ldb, ldc, alpha, beta, panel,     &
     &  registry)
          TYPE(libxs_tas_t), INTENT(INOUT) :: plan
          INTEGER(C_INT), INTENT(IN) :: datatype
          CHARACTER, INTENT(IN), VALUE :: transa, transb
          INTEGER(C_INT), INTENT(IN) :: m, n, k, lda, ldb, ldc
          REAL(C_DOUBLE), INTENT(IN) :: alpha, beta
          INTEGER(C_INT), INTENT(IN), OPTIONAL :: panel
          TYPE(C_PTR), INTENT(IN), OPTIONAL :: registry
          INTEGER(C_INT) :: libxs_tas_dispatch
          plan%shape%datatype = datatype
          plan%shape%transa = transa; plan%shape%transb = transb
          plan%shape%m = m; plan%shape%n = n; plan%shape%k = k
          plan%shape%lda = lda; plan%shape%ldb = ldb
          plan%shape%ldc = ldc
          plan%shape%alpha = alpha; plan%shape%beta = beta
          plan%dim = C_NULL_CHAR
          libxs_tas_dispatch = 1
        END FUNCTION

        SUBROUTINE libxs_tas_plan(plan, a, b, c)
          TYPE(libxs_tas_t), INTENT(IN) :: plan
          TYPE(C_PTR), INTENT(IN), VALUE :: a, b
          TYPE(C_PTR), VALUE :: c
          CALL internal_tas_blas(plan%shape, a, b, c)
        END SUBROUTINE

        SUBROUTINE libxs_tas_direct(datatype, transa, transb,           &
     &  m, n, k, lda, ldb, ldc, alpha, beta, a, b, c, panel, registry)
          INTEGER(C_INT), INTENT(IN) :: datatype
          CHARACTER, INTENT(IN), VALUE :: transa, transb
          INTEGER(C_INT), INTENT(IN) :: m, n, k, lda, ldb, ldc
          REAL(C_DOUBLE), INTENT(IN) :: alpha, beta
          TYPE(C_PTR), INTENT(IN), VALUE :: a, b
          TYPE(C_PTR), VALUE :: c
          INTEGER(C_INT), INTENT(IN), OPTIONAL :: panel
          TYPE(C_PTR), INTENT(IN), OPTIONAL :: registry
          TYPE(libxs_tas_t) :: plan
          IF (0 .NE. libxs_tas_dispatch(plan, datatype, transa, transb, &
     &      m, n, k, lda, ldb, ldc, alpha, beta)) THEN
            CALL internal_tas_blas(plan%shape, a, b, c)
          END IF
        END SUBROUTINE

        SUBROUTINE libxs_tas_task(plan, a, b, c, tid, ntasks)
          TYPE(libxs_tas_t), INTENT(IN) :: plan
          TYPE(C_PTR), INTENT(IN), VALUE :: a, b
          TYPE(C_PTR), VALUE :: c
          INTEGER(C_INT), INTENT(IN), VALUE :: tid, ntasks
          IF (0 .EQ. tid .AND. 0 .LT. ntasks) THEN
            CALL internal_tas_blas(plan%shape, a, b, c)
          END IF
        END SUBROUTINE

        FUNCTION libxs_tas_ntasks(plan, nthreads)
          TYPE(libxs_tas_t), INTENT(IN) :: plan
          INTEGER(C_INT), INTENT(IN), VALUE :: nthreads
          INTEGER(C_INT) :: libxs_tas_ntasks
          libxs_tas_ntasks = 1
        END FUNCTION

        SUBROUTINE libxs_tas_release(plan)
          TYPE(libxs_tas_t), INTENT(INOUT) :: plan
          plan%scratch = C_NULL_PTR
        END SUBROUTINE
#endif
      END MODULE
