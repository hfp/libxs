# Ozaki: Emulated GEMM

GEMM in double or single precision (real or complex) computed from integer products (`libxs_ozaki.h`), i.e., by the Ozaki scheme: Ozaki-1 splits the significands into int8 slices, Ozaki-2 into residues of a set of moduli (CRT). The host computes it with VNNI or AMX, or with LIBXSMM's int8 kernels if LIBXSMM is linked, and a device can take part (see Device). The [Ozaki sample](samples/libxs_ozaki.md) intercepts the BLAS GEMMs of an application and checks the accuracy against the original BLAS.

## Handle

```C
typedef struct libxs_ozaki_config_t {
  int scheme, ndecomp, triangular, trim, groups, maxk;
  int carrier, complex3m, tm, tn;
  int verbosity, device;
} libxs_ozaki_config_t;

libxs_ozaki_t* libxs_ozaki_create(const libxs_ozaki_config_t* config,
  const libxs_ozaki_device_t* device);

libxs_ozaki_t* libxs_ozaki_create_rt(const libxs_ozaki_config_t* config,
  const libxs_ozaki_device_t* device, const libxs_gemm_backend_t* backend);

void libxs_ozaki_release(libxs_ozaki_t* ozaki);
```

A zero-initialized configuration (or NULL) means automatic throughout:

| Field      | Meaning                                                                    | 0 (automatic)                |
|------------|----------------------------------------------------------------------------|------------------------------|
| scheme     | 1: slices (Ozaki-1), 2: residues (Ozaki-2)                                 | Ozaki-1 with AMX, else Ozaki-2 |
| ndecomp    | Slices (Ozaki-1) or moduli (Ozaki-2)                                       | F64: 8 or 16, F32: 4 or 9    |
| triangular | >0: pairs of slices as a triangle with mirrors, <0: all pairs              | by size (LIBXS_OZAKI_SYM_XOVER) |
| trim       | Diagonals (Ozaki-1) or moduli (Ozaki-2) left out, negative adds them back  | none left out                |
| groups     | K-grouping of Ozaki-2 on a device                                          | off                          |
| maxk       | K per preprocessing pass, <0: all of K                                     | 32768                        |
| carrier    | `LIBXS_DATATYPE_I8` or `LIBXS_DATATYPE_BF16` (device)                      | probe                        |
| complex3m  | >0: complex 3M, <0: block embedding only (device)                          | by size                      |
| tm, tn     | Tile (device)                                                              | automatic                    |
| verbosity  | Diagnostics (never statistics)                                             | quiet                        |
| device     | <0: the host only (see Device)                                             | registered device, if any    |

A positive trim loses accuracy (about 7 bits per diagonal of Ozaki-1). `libxs_ozaki_create` is an inline that detects LIBXSMM at the caller's compile time like [libxs_gemm_dispatch](libxs_gemm.md#dispatch), and `libxs_ozaki_create_rt` takes the backend explicitly (`xgemm_dispatch`), otherwise LIBXSMM is found at runtime if linked. The handle takes the device: `libxs_ozaki_release` releases it.

## Call

```C
int libxs_ozaki_gemm(libxs_ozaki_t* ozaki, libxs_data_t datatype, char transa, char transb,
  int m, int n, int k, const void* alpha, const void* a, int lda, const void* b, int ldb,
  const void* beta, void* c, int ldc);

void libxs_ozaki_invalidate(libxs_ozaki_t* ozaki, const void* a, const void* b);
```

C := alpha\*op(A)\*op(B) + beta\*C, column-major in host memory, with datatype `LIBXS_DATATYPE_F64`, `F32`, `C64`, or `C32` (alpha and beta point to a value of that type, i.e., two values if complex), and op given by `'N'`, `'T'`, or `'C'` (complex). A complex GEMM on the host is one real GEMM of the block embedding. The call returns `EXIT_FAILURE` if nothing was computed, e.g., m, n, or k not positive, and then the caller computes otherwise. A handle may serve concurrent calls. `libxs_ozaki_invalidate` tells a device that a or b changed since it saw them (either may be NULL).

## Statistics

```C
typedef struct libxs_ozaki_info_t {
  libxs_ozaki_config_t config;
  const char* device;
  const char* declined;
  size_t ncalls, ncomplex, ndevice, ndeclined, nhits, nmisses, nnative;
} libxs_ozaki_info_t;

void libxs_ozaki_info(const libxs_ozaki_t* ozaki, libxs_ozaki_info_t* info);
```

What a handle did: calls (complex ones as well), GEMMs computed by the device or declined by it (with the reason of the last decline), preprocessed operands reused or not by a device, and GEMMs a device declined for accuracy (`nnative`). The configuration has the scheme resolved, by the device if there is one. The accuracy is not known to the library: comparing against a reference is up to the caller (the sample does).

## Device

```C
typedef struct libxs_ozaki_device_t {
  int (*gemm)(void* ctx, libxs_data_t datatype, char transa, char transb, int m, int n, int k,
    const void* alpha, const void* a, int lda, const void* b, int ldb,
    const void* beta, void* c, int ldc);
  void (*invalidate)(void* ctx, const void* a, const void* b);
  void (*info)(void* ctx, libxs_ozaki_info_t* info);
  void (*release)(void* ctx);
  void* ctx;
} libxs_ozaki_device_t;
```

A device computes a GEMM before it returns (host operands), or declines (`EXIT_FAILURE`) and then the host computes it. A device that declines for accuracy (`LIBXS_OZAKI_NATIVE`), i.e., its emulation cannot meet its target on these operands, leaves C untouched (or beta is zero), and `libxs_ozaki_gemm` then returns `EXIT_FAILURE` instead of emulating on the host, which would not do better: the caller's native GEMM computes C. Any function but `gemm` may be NULL. LIBXSTREAM provides a device for OpenCL.

```C
typedef int (*libxs_ozaki_provider_t)(const libxs_ozaki_config_t* config, libxs_ozaki_device_t* device);
void libxs_ozaki_register(libxs_ozaki_provider_t provider);
```

A handle created without a device asks the registered provider for one (NULL withdraws it), unless its configuration says `device < 0` or `LIBXS_OZAKI_DEVICE=0`. LIBXSTREAM registers its device when initialized, hence an application which uses LIBXSTREAM computes its Ozaki GEMMs on the device, from C or Fortran, without asking for it.

## Fortran

```fortran
TYPE(C_PTR) :: ozaki
ozaki = libxs_ozaki_create([config] [, device] [, xgemm_dispatch])
CALL libxs_ozaki_gemm(ozaki, transa, transb, m, n, k,
     &  alpha, a, lda, b, ldb, beta, c, ldc [, info])
CALL libxs_ozaki_info(ozaki, info)
CALL libxs_ozaki_invalidate(ozaki, a, b)
CALL libxs_ozaki_release(ozaki)
```

- **Datatype:** the kind of alpha and beta selects it: `REAL(C_DOUBLE)`, `REAL(C_FLOAT)`, `COMPLEX(C_DOUBLE_COMPLEX)`, or `COMPLEX(C_FLOAT_COMPLEX)`.
- **Arguments:** a, b, and c are `C_LOC` pointers, and `libxs_ozaki_invalidate` takes `C_NULL_PTR` for a matrix that did not change. `config` is a `TYPE(libxs_ozaki_config_t)`, whose defaults mean automatic.
- **Errors:** `info` receives the status (0: success); otherwise nothing was computed and the caller computes the GEMM. Without `info`, success is assumed: a GEMM fails only for invalid arguments or out of memory, since the host computes what a device declines.
- **Statistics:** `device` and `declined` of `TYPE(libxs_ozaki_info_t)` are `C_PTR` to C strings.
- **Device:** the registered device unless `config%device` is negative (see Device), or an explicit `TYPE(libxs_ozaki_device_t)` as an implementation provides it (`C_FUNPTR` and `C_PTR` members).
- **LIBXSMM:** module LIBXS takes the OPTIONAL `xgemm_dispatch`, otherwise LIBXSMM is found at runtime if it is linked. Module LIBXS_JIT fills it in (`-D__LIBXSMM`).

## Compile-Time Tuning

    LIBXS_OZAKI_BLOCK_M   Rows of a tile (default: 16)
    LIBXS_OZAKI_BLOCK_N   Columns of a tile (default: 16, the panels require 16)
    LIBXS_OZAKI_BLOCK_K   K-block of the panels (default: 16; 16, 32, or 64)
    LIBXS_OZAKI_KGROUP    K per preprocessing pass by default (default: 32768)
    LIBXS_OZAKI2_BATCH    Elements per reconstruction batch of Ozaki-2 (default: 16)

## Environment Variables

    LIBXS_OZAKI_AMX=0|1      0: VNNI, 1: AMX (default: AMX for Ozaki-1,
                             and for Ozaki-2 above a size). A request
                             which cannot be served says why.
    LIBXS_OZAKI_XSMM=0|1     LIBXSMM's int8 kernels if linked (default: 1).
    LIBXS_OZAKI_SYM_XOVER=n  Largest of M, N, K from which an automatic
                             triangular takes all pairs (default: 2048).
    LIBXS_OZAKI_DECAY=0..4   Ozaki-1: K-permutation (libxs_sort_t) and a
                             decay diagnostic on stderr (default: 0).
                             Nonzero also selects Ozaki-1 if automatic.
    LIBXS_OZAKI_DEVICE=0     The host only, i.e., no registered device
                             (default: the registered device, if any).
