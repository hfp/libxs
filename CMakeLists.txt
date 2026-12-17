cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

set(LIBXS_VERSION_FILE "${CMAKE_CURRENT_SOURCE_DIR}/version.txt")
if(NOT EXISTS "${LIBXS_VERSION_FILE}")
  message(FATAL_ERROR "Missing ${LIBXS_VERSION_FILE}")
endif()

file(READ "${LIBXS_VERSION_FILE}" LIBXS_VERSION)
string(STRIP "${LIBXS_VERSION}" LIBXS_VERSION)
if(NOT LIBXS_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
  message(
    FATAL_ERROR
    "Invalid version '${LIBXS_VERSION}' in ${LIBXS_VERSION_FILE}; expected MAJOR.MINOR.PATCH"
  )
endif()

project(libxs VERSION "${LIBXS_VERSION}" LANGUAGES C)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CMakeDependentOption)
include(CheckCCompilerFlag)
include(CheckLanguage)

# auto-detect only if not given, an explicit -DLIBXS_FORTRAN=OFF is honored
set(_libxs_fortran OFF)
if(NOT DEFINED LIBXS_FORTRAN OR LIBXS_FORTRAN)
  check_language(Fortran)
  if(CMAKE_Fortran_COMPILER)
    set(_libxs_fortran ON)
  endif()
endif()

option(
  LIBXS_FORTRAN
  "Build Fortran module interface (auto-detected if not set)"
  ${_libxs_fortran}
)
option(
  LIBXS_INSTALL_HEADER_ONLY
  "Install the header-only implementation sources"
  OFF
)

option(BUILD_TESTING "Build unit tests" OFF)
option(LIBXS_BUILD_SAMPLES "Build samples; requires BLAS" "${BUILD_TESTING}")

cmake_dependent_option(
  LIBXS_FORTRAN_OMP
  "Enable OpenMP in the Fortran module"
  OFF
  "LIBXS_FORTRAN"
  OFF
)
cmake_dependent_option(
  LIBXS_SAMPLES_OMP
  "Enable OpenMP in samples and tests"
  ON
  "BUILD_TESTING OR LIBXS_BUILD_SAMPLES"
  OFF
)
cmake_dependent_option(
  LIBXS_SAMPLES_MPI
  "Build the SYRK sample with MPI (distributed SYRK, as make MPI=1)"
  OFF
  "LIBXS_FORTRAN AND LIBXS_BUILD_SAMPLES"
  OFF
)

if(LIBXS_FORTRAN)
  if(NOT CMAKE_Fortran_COMPILER)
    message(FATAL_ERROR "LIBXS_FORTRAN requested but no Fortran compiler found")
  endif()
  enable_language(Fortran)
endif()
unset(_libxs_fortran)

# Set default build type (multi-config generators select at build time)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Build type" FORCE)
  # Set the possible values of build type for cmake-gui
  set_property(
    CACHE CMAKE_BUILD_TYPE
    PROPERTY STRINGS "Debug" "Release" "RelWithDebInfo" "MinSizeRel"
  )
endif()

set(LIBXS_ROOT_DIR "${PROJECT_SOURCE_DIR}")
set(LIBXS_INCLUDE_DIR "${LIBXS_ROOT_DIR}/libxs")
if(NOT CMAKE_INSTALL_Fortran_MODULES)
  set(CMAKE_INSTALL_Fortran_MODULES "${CMAKE_INSTALL_INCLUDEDIR}/libxs")
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_SKIP_TEST_ALL_DEPENDENCY FALSE)
include(CTest)

# Generate libxs_version.h in the build tree.
set(LIBXS_VERSION_HEADER "${PROJECT_BINARY_DIR}/libxs_version.h")
set(LIBXS_VERSION_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/scripts/tool_version.sh")

if(NOT EXISTS "${LIBXS_VERSION_SCRIPT}")
  message(FATAL_ERROR "Missing ${LIBXS_VERSION_SCRIPT}")
endif()

find_program(SH_EXECUTABLE NAMES sh bash REQUIRED)

# -1 means "emit full C header" (see tool_version.sh)
execute_process(
  COMMAND "${SH_EXECUTABLE}" "${LIBXS_VERSION_SCRIPT}" libxs -1
  OUTPUT_FILE "${LIBXS_VERSION_HEADER}"
  RESULT_VARIABLE LIBXS_VERSION_RC
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

if(NOT LIBXS_VERSION_RC EQUAL 0)
  message(FATAL_ERROR "tool_version.sh failed with code ${LIBXS_VERSION_RC}")
endif()

# libxs_macros.h includes "libxs_version.h", i.e. a header left in the source
# tree by a GNU Make build takes precedence over the generated header.
if(EXISTS "${LIBXS_INCLUDE_DIR}/libxs_version.h")
  message(
    WARNING
    "${LIBXS_INCLUDE_DIR}/libxs_version.h shadows the generated "
    "header (run \"make realclean\" to build a consistent version)."
  )
endif()

# Re-run on reconfigure whenever version metadata changes.
set_property(
  DIRECTORY
  APPEND
  PROPERTY
    CMAKE_CONFIGURE_DEPENDS "${LIBXS_VERSION_FILE}" "${LIBXS_VERSION_SCRIPT}"
)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

set(_libxs_openmp_components)
if(LIBXS_SAMPLES_OMP)
  list(APPEND _libxs_openmp_components C)
  if(LIBXS_FORTRAN AND LIBXS_BUILD_SAMPLES)
    list(APPEND _libxs_openmp_components Fortran)
  endif()
endif()
if(LIBXS_FORTRAN_OMP)
  list(APPEND _libxs_openmp_components Fortran)
endif()
if(_libxs_openmp_components)
  # Homebrew's libomp is keg-only. Supply a search hint, not compiler flags.
  if(
    APPLE
    AND CMAKE_C_COMPILER_ID MATCHES "^(AppleClang|Clang)$"
    AND NOT DEFINED OpenMP_ROOT
    AND NOT DEFINED ENV{OpenMP_ROOT}
  )
    find_program(LIBXS_BREW NAMES brew)
    if(LIBXS_BREW)
      execute_process(
        COMMAND "${LIBXS_BREW}" --prefix libomp
        OUTPUT_VARIABLE _libxs_libomp_prefix
        RESULT_VARIABLE _libxs_libomp_result
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
      )
      if(
        _libxs_libomp_result EQUAL 0
        AND IS_DIRECTORY "${_libxs_libomp_prefix}"
      )
        set(OpenMP_ROOT "${_libxs_libomp_prefix}")
      endif()
    endif()
  endif()
  list(REMOVE_DUPLICATES _libxs_openmp_components)
  find_package(OpenMP REQUIRED COMPONENTS ${_libxs_openmp_components})
endif()
unset(_libxs_openmp_components)

include(CheckLibraryExists)
set(LIBXS_PUBLIC_LIBRARIES Threads::Threads ${CMAKE_DL_LIBS})
check_library_exists(m sqrt "" LIBXS_HAS_LIBM)
if(LIBXS_HAS_LIBM)
  list(APPEND LIBXS_PUBLIC_LIBRARIES m)
endif()
check_library_exists(rt clock_gettime "" LIBXS_HAS_LIBRT)
if(LIBXS_HAS_LIBRT)
  list(APPEND LIBXS_PUBLIC_LIBRARIES rt)
endif()

# C includes name the prefix (<libxs/...>); the directory itself is searched by
# Fortran only (INCLUDE'd .fi files, libxs_jit.F compiled by consumers)
function(libxs_install_path_ var path)
  if(IS_ABSOLUTE "${path}")
    set(${var} "${path}" PARENT_SCOPE)
  else()
    set(${var} "$<INSTALL_PREFIX>/${path}" PARENT_SCOPE)
  endif()
endfunction()
libxs_install_path_(_libxs_install_incdir "${CMAKE_INSTALL_INCLUDEDIR}/libxs")
set(
  LIBXS_PUBLIC_INCLUDE_DIRS
  $<BUILD_INTERFACE:${LIBXS_ROOT_DIR}>
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  $<$<COMPILE_LANGUAGE:Fortran>:$<BUILD_INTERFACE:${LIBXS_INCLUDE_DIR}>>
  $<$<COMPILE_LANGUAGE:Fortran>:$<INSTALL_INTERFACE:${_libxs_install_incdir}>>
)
unset(_libxs_install_incdir)

file(
  GLOB LIBXS_SRCS
  LIST_DIRECTORIES false
  CONFIGURE_DEPENDS
  "${LIBXS_ROOT_DIR}/src/*.c"
)

if(LIBXS_FORTRAN)
  list(APPEND LIBXS_SRCS "${LIBXS_INCLUDE_DIR}/libxs.f")
endif()

add_library(libxs ${LIBXS_SRCS})
add_library(libxs::libxs ALIAS libxs)
set_target_properties(
  libxs
  PROPERTIES
    OUTPUT_NAME xs
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    POSITION_INDEPENDENT_CODE ON
)

target_compile_definitions(libxs PRIVATE LIBXS_BUILD=1)

# OpenMP SIMD needs no threading runtime. Keep it off the Fortran module, where
# SIMD-only flags would also activate conditional calls to omp_*.
if(CMAKE_C_COMPILER_ID STREQUAL "Intel")
  set(_libxs_simd_flag "-qopenmp-simd")
else()
  set(_libxs_simd_flag "-fopenmp-simd")
endif()
check_c_compiler_flag("${_libxs_simd_flag}" LIBXS_C_HAS_OPENMP_SIMD)
if(LIBXS_C_HAS_OPENMP_SIMD)
  target_compile_options(
    libxs
    PRIVATE $<$<COMPILE_LANGUAGE:C>:${_libxs_simd_flag}>
  )
  target_compile_definitions(
    libxs
    PRIVATE $<$<COMPILE_LANGUAGE:C>:__OPENMP_SIMD>
  )
endif()
unset(_libxs_simd_flag)

# No errno from math functions: sqrt and the like become an instruction rather than a libm call.
check_c_compiler_flag("-fno-math-errno" LIBXS_C_HAS_NO_MATH_ERRNO)
if(LIBXS_C_HAS_NO_MATH_ERRNO)
  target_compile_options(
    libxs
    PRIVATE $<$<COMPILE_LANGUAGE:C>:-fno-math-errno>
  )
endif()

target_include_directories(
  libxs
  PUBLIC "${LIBXS_PUBLIC_INCLUDE_DIRS}"
  PRIVATE "${LIBXS_ROOT_DIR}/src"
)

target_link_libraries(libxs PUBLIC ${LIBXS_PUBLIC_LIBRARIES})

if(LIBXS_FORTRAN)
  # Export runtime libraries without requiring C-only consumers to enable
  # Fortran just to resolve the OpenMP::OpenMP_Fortran target.
  if(LIBXS_FORTRAN_OMP)
    target_link_libraries(
      libxs
      PRIVATE
        $<BUILD_INTERFACE:OpenMP::OpenMP_Fortran>
        "$<INSTALL_INTERFACE:${OpenMP_Fortran_LIBRARIES}>"
    )
  endif()
  set(LIBXS_Fortran_MODULE_DIR "${CMAKE_CURRENT_BINARY_DIR}/mod")
  set_target_properties(
    libxs
    PROPERTIES Fortran_MODULE_DIRECTORY "${LIBXS_Fortran_MODULE_DIR}"
  )
  libxs_install_path_(_libxs_install_moddir "${CMAKE_INSTALL_Fortran_MODULES}")
  target_include_directories(
    libxs
    PUBLIC
      $<$<COMPILE_LANGUAGE:Fortran>:$<BUILD_INTERFACE:${LIBXS_Fortran_MODULE_DIR}>>
      $<$<COMPILE_LANGUAGE:Fortran>:$<INSTALL_INTERFACE:${_libxs_install_moddir}>>
  )
  unset(_libxs_install_moddir)
endif()

if(LIBXS_BUILD_SAMPLES)
  add_subdirectory(samples)
endif()
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

# Pkg-config file
set(PREFIX "${CMAKE_INSTALL_PREFIX}")
set(INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}/libxs")
set(LIBDIR "\${prefix}/${CMAKE_INSTALL_LIBDIR}")
set(PROJECT "libxs")
set(
  DESCRIPTION
  "Portable C library providing building blocks for memory operations, numerics, synchronization, and more"
)
set(URL "https://github.com/hfp/libxs/")
set(VERSION "${PROJECT_VERSION}")
if(BUILD_SHARED_LIBS)
  set(LIBS "-L\${libdir} -lxs")
else()
  set(LIBS "\${libdir}/libxs.a")
endif()
# pkg-config needs the runtime libraries rather than CMake imported targets.
set(LIBXS_PRIVATE_LIBRARIES ${CMAKE_DL_LIBS})
if(LIBXS_FORTRAN_OMP)
  list(APPEND LIBXS_PRIVATE_LIBRARIES ${OpenMP_Fortran_LIBRARIES})
endif()
list(REMOVE_DUPLICATES LIBXS_PRIVATE_LIBRARIES)
set(LIBS_PRIVATE "Libs.private:")
if(CMAKE_THREAD_LIBS_INIT)
  string(APPEND LIBS_PRIVATE " ${CMAKE_THREAD_LIBS_INIT}")
endif()
foreach(lib IN LISTS LIBXS_PRIVATE_LIBRARIES)
  if(IS_ABSOLUTE "${lib}" OR lib MATCHES "^-")
    string(APPEND LIBS_PRIVATE " ${lib}")
  else()
    string(APPEND LIBS_PRIVATE " -l${lib}")
  endif()
endforeach()
if(LIBXS_HAS_LIBM)
  string(APPEND LIBS_PRIVATE " -lm")
endif()
if(LIBXS_HAS_LIBRT)
  string(APPEND LIBS_PRIVATE " -lrt")
endif()

configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/scripts/libxs.pc.in"
  "${CMAKE_CURRENT_BINARY_DIR}/libxs.pc"
  @ONLY
)

# CMake package config files
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/scripts/libxs-config.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/libxs-config.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/libxs"
  PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR
)

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/libxs-config-version.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

# Installation rules
install(TARGETS libxs EXPORT libxs-targets)

# Install public headers.
install(
  DIRECTORY "${LIBXS_INCLUDE_DIR}/"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/libxs"
  FILES_MATCHING
  PATTERN "*.h"
  PATTERN "*.f"
  PATTERN "*.fi"
  PATTERN "*.F"
  PATTERN "libxs_source.h" EXCLUDE
)
install(
  FILES "${LIBXS_VERSION_HEADER}"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/libxs"
)

# Install the optional header-only implementation.
if(LIBXS_INSTALL_HEADER_ONLY)
  file(READ "${LIBXS_INCLUDE_DIR}/libxs_source.h" LIBXS_SOURCE_HEADER)
  string(REPLACE "../src/" "src/" LIBXS_SOURCE_HEADER "${LIBXS_SOURCE_HEADER}")
  file(
    WRITE "${CMAKE_CURRENT_BINARY_DIR}/libxs_source.h"
    "${LIBXS_SOURCE_HEADER}"
  )

  install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/libxs_source.h"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/libxs"
  )
  install(
    DIRECTORY "${LIBXS_ROOT_DIR}/src/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/libxs/src"
    FILES_MATCHING
    PATTERN "*.c"
    PATTERN "*.h"
  )
endif()

if(LIBXS_FORTRAN)
  install(
    DIRECTORY "${LIBXS_Fortran_MODULE_DIR}/"
    DESTINATION "${CMAKE_INSTALL_Fortran_MODULES}"
    FILES_MATCHING
    PATTERN "*.mod"
  )
endif()

# Install pkg-config files. The GNU Make build installs a flavor-specific file
# with libxs.pc as an alias, i.e. consumers such as LIBXSTREAM refer to
# libxs-static; install both names to stay interchangeable.
if(BUILD_SHARED_LIBS)
  set(LIBXS_PC_FLAVOR "libxs-shared.pc")
else()
  set(LIBXS_PC_FLAVOR "libxs-static.pc")
endif()
install(
  FILES "${CMAKE_CURRENT_BINARY_DIR}/libxs.pc"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)
install(
  FILES "${CMAKE_CURRENT_BINARY_DIR}/libxs.pc"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
  RENAME "${LIBXS_PC_FLAVOR}"
)

# CMake package config export
install(
  EXPORT libxs-targets
  FILE libxs-targets.cmake
  NAMESPACE libxs::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/libxs"
)

install(
  FILES
    "${CMAKE_CURRENT_BINARY_DIR}/libxs-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/libxs-config-version.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/libxs"
)

# Install documentation.
install(
  DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/documentation/"
  DESTINATION "${CMAKE_INSTALL_DOCDIR}"
  FILES_MATCHING
  PATTERN "*.md"
  PATTERN "*.pdf"
  PATTERN "*.css"
  PATTERN "*.png"
  PATTERN "tests" EXCLUDE
  PATTERN "libxs_present.md" EXCLUDE
  PATTERN "libxs_samples.md" EXCLUDE
  PATTERN "libxs_scripts.md" EXCLUDE
  PATTERN "libxs_fortran.md" EXCLUDE
)

# Install Makefile build support files. The three helpers are PROGRAMS rather
# than FILES: Makefile.inc runs them by path (MKTEMP, FLOCK, and .state.sh in a
# shell function), so a 644 copy breaks a consumer of the installed tree.
set(LIBXS_SHARE_DIR "${CMAKE_INSTALL_DATADIR}/libxs")

install(
  PROGRAMS
    "${CMAKE_CURRENT_SOURCE_DIR}/.state.sh"
    "${CMAKE_CURRENT_SOURCE_DIR}/.mktmp.sh"
    "${CMAKE_CURRENT_SOURCE_DIR}/.flock.sh"
  DESTINATION "${LIBXS_SHARE_DIR}"
)

install(
  FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/Makefile.inc"
    "${CMAKE_CURRENT_SOURCE_DIR}/.md2pdf.lua"
  DESTINATION "${LIBXS_SHARE_DIR}"
)
