/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef PREDICT_ARGS_H
#define PREDICT_ARGS_H

/**
 * Command line convention shared by the prediction samples.  A token is either
 * a bare number, which fills the next positional slot, or a keyword, which may
 * be written anywhere.  A token that is neither is refused.
 *
 * The samples used to look for keywords only past a fixed position, so a
 * keyword written where a number was expected became atof("xgb") == 0: the run
 * trained on two rows, reported an accuracy for them, and exited successfully.
 * Refusing the token is the point of this file, and letting keywords float is
 * what makes refusing it safe rather than merely stricter.
 */

#include <libxs/libxs_predict.h>
#if defined(_OPENMP)
# include <omp.h>
#endif


/** Non-zero if the whole token is a number, and therefore a positional. */
LIBXS_INLINE int predict_isnum(const char* arg)
{
  int result = 0;
  if (NULL != arg && '\0' != *arg) {
    char* end = NULL;
    strtod(arg, &end);
    result = (NULL != end && '\0' == *end) ? 1 : 0;
  }
  return result;
}


/**
 * Non-zero if the token is exactly this keyword.  Comparing the whole word
 * rather than its first letter is what keeps a file named `results.csv` from
 * being read as a request for a random forest.
 */
LIBXS_INLINE int predict_iskey(const char* arg, const char* name)
{
  return (NULL != arg && NULL != name && 0 == strcmp(arg, name)) ? 1 : 0;
}


/**
 * Keyword carrying an optional value, written as `name` or `name<number>`.
 * Non-zero when the token is this keyword, yielding either the value written
 * or the supplied default.
 */
LIBXS_INLINE int predict_keyval(const char* arg, const char* name,
  double dflt, double* value)
{
  const size_t n = (NULL != name) ? strlen(name) : 0;
  int result = 0;
  if (NULL != arg && 0 < n && NULL != value && 0 == strncmp(arg, name, n)) {
    const char* rest = arg + n;
    if ('\0' == *rest) {
      *value = dflt;
      result = 1;
    }
    else if (0 != predict_isnum(rest)) {
      *value = atof(rest);
      result = 1;
    }
  }
  return result;
}

/**
 * Non-zero if every listed positional slot is either absent or a number,
 * reporting the first that is not. For the samples whose slots are fixed by
 * position and mix numbers with names: there a word in a number's place read
 * as zero and the run went ahead on it.
 */
LIBXS_INLINE int predict_slots_ok(int argc, char* argv[],
  const int slots[], int nslots)
{
  int result = 1, i;
  for (i = 0; i < nslots && 0 != result; ++i) {
    const int s = slots[i];
    if (s < argc && 0 == predict_isnum(argv[s])) {
      fprintf(stderr, "Argument %d \"%s\" is not a number.\n", s, argv[s]);
      result = 0;
    }
  }
  return result;
}


/**
 * Non-zero if a training fraction leaves both a training and a held-out part,
 * reporting why not otherwise. The samples size the training part from it and
 * read the remainder as held out: above one that read past the corpus, which
 * only an assertion guards, and at zero it trained on the floor count alone.
 */
LIBXS_INLINE int predict_split_ok(double split)
{
  const int result = (0 < split && 1 > split) ? 1 : 0;
  if (0 == result) {
    fprintf(stderr, "Training fraction %g is outside (0, 1).\n", split);
  }
  return result;
}


/* Builds the model with every thread there is, or with the calling one without OpenMP. */
LIBXS_INLINE int predict_build(libxs_predict_t* model, int nclusters, int order, double quality)
{
  int result = EXIT_FAILURE;
#if defined(_OPENMP)
# pragma omp parallel
  { const int tid = omp_get_thread_num();
    const int built = libxs_predict_build_task(model, nclusters, order, quality,
      tid, omp_get_num_threads());
    if (0 == tid) result = built;
  }
#else
  result = libxs_predict_build(model, nclusters, order, quality);
#endif
  return result;
}


/* The file PREDICT_ERRORS names, opened once for appending; NULL without it. */
LIBXS_INLINE FILE* predict_errors_file(void)
{
  static FILE* file = NULL;
  static int init = 0;
  if (0 == init) {
    const char* const path = getenv("PREDICT_ERRORS");
    if (NULL != path && '\0' != *path) file = fopen(path, "a");
    init = 1;
  }
  return file;
}


/**
 * With PREDICT_ERRORS naming a file, appends one line per held-out window and
 * step: the label, the window's origin, the step and the signed error (forecast
 * less actual). Two tables of one run, or two runs, can then be compared window
 * by window, e.g. by a Diebold-Mariano test, which totals alone cannot carry.
 */
LIBXS_INLINE void predict_error(const char* label, int origin, int step, double error)
{
  FILE* const file = predict_errors_file();
  if (NULL != file) fprintf(file, "%s %d %d %.17g\n", label, origin, step, error);
}


/**
 * Like predict_error, with the actual value as a fifth column: a loss that is
 * not a function of the error alone (QLIKE of a variance) needs both, and the
 * forecast is the error plus the actual value.
 */
LIBXS_INLINE void predict_forecast(const char* label, int origin, int step,
  double forecast, double actual)
{
  FILE* const file = predict_errors_file();
  if (NULL != file) {
    fprintf(file, "%s %d %d %.17g %.17g\n", label, origin, step, forecast - actual, actual);
  }
}

#endif /*PREDICT_ARGS_H*/
