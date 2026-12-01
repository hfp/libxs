/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxs/libxs_predict.h>
#include <libxs/libxs_mhd.h>
#include <libxs/libxs_perm.h>
#include <libxs/libxs_timer.h>

#if defined(_OPENMP)
# include <omp.h>
#endif
#if defined(__XGBOOST)
# include "predict_xgb.h"
#endif
#include "predict_args.h"


/**
 * GFLOPS is loaded as an output like any other, so the schema does not depend on
 * whether a particular CSV publishes it: a file that withholds it carries a
 * column of zeros, which is a constant every per-output mode reproduces exactly,
 * so it predicts zero and is hidden from the report rather than special-cased on
 * the way in. NPARAM separates the kernel parameters from it - a configuration
 * is built from the parameters alone, and an exact match on a throughput is not
 * a meaningful question.
 */
enum { NINPUTS = 3, NPARAM = 16, NOUTPUTS = 17, PERF_OUTPUT = NPARAM };


static const char input_names[] = "M,N,K";
static const char output_names[] =
  "BS,BM,BN,BK,WS,WG,LU,NZ,AL,TB,TC,AP,AA,AB,AC,XF,GFLOPS";
/**
 * The parameters reported gated: every one the table gives more than one value,
 * since a deployment takes each parameter by its own confidence and none of them
 * is special. Selected once the table is loaded (see confidence_select).
 */
static int confidence_outputs[NPARAM];
static int nconfidence;


static int evaluate(libxs_predict_t* model,
  const libxs_predict_t* reference, int ntotal, const char trained[],
  int use_xgb, double quantile_level);
static int write_confidence_maps(const char* prefix, const void* buffer,
  size_t size, const libxs_predict_t* reference, int ntotal);
static double deployment_share(const libxs_predict_info_t* info, double gate);
static double median_confidence(const libxs_predict_info_t* info);
static int gate_list(double gates[], int capacity);
static void confidence_select(const libxs_predict_t* source, int ntotal);
static const char* mode_name(int decompose);


int main(int argc, char* argv[])
{
  const char *filename, *modelfile, *confidence_prefix;
  const char* const holdout = getenv("HOLDOUT");
  double quality = 0, smooth = 0, consistency = 0;
  double quantile = 0, eval_fraction = 0.8, trees = 0;
  int argi = 1, mode = LIBXS_PREDICT_AUTO;
  int decompose = LIBXS_PREDICT_AUTO_DECOMPOSE;
  int order_arg = 0, shuffle_split = 0, use_xgb = 0;
  int result = EXIT_FAILURE;

  libxs_init();

  /**
   * A keyword is recognized wherever it appears and the remaining tokens keep
   * their order as file names. Position used to carry the distinction - all
   * keywords first, then the files - which reads a keyword written after a file
   * name as another file name: `... corpus.csv xgb` silently SAVED A MODEL to a
   * file called `xgb` and ran without the comparison it was asked for. Nothing
   * needed position to be told apart, because `predict_iskey` matches a whole
   * word and never reads `results.csv` as `rf`.
   *
   * A file genuinely named after a keyword is the case this gives up, and it is
   * the rarer accident of the two; `./file` names it unambiguously.
   */
  { const char* positional[3];
    int npos = 0;
    for (; argi < argc; ++argi) {
      const char* arg = argv[argi];
      /* ahead of the fraction: "-4" is a number too, and taken as a fraction it
       * made the order option unreachable and trained on a single entry */
      if ('-' == arg[0] && '0' <= arg[1] && '9' >= arg[1] && 0 == order_arg) {
        order_arg = atoi(arg);
      }
      else if (0 != predict_isnum(arg)) eval_fraction = atof(arg);
      else if (0 != predict_iskey(arg, "auto")) mode = LIBXS_PREDICT_AUTO;
      else if (0 != predict_iskey(arg, "cat")) mode = LIBXS_PREDICT_CLASSIFY;
      else if (0 != predict_iskey(arg, "interp")) {
        mode = LIBXS_PREDICT_INTERPOLATE;
      }
      else if (0 != predict_iskey(arg, "mix")) shuffle_split = 1;
      else if (0 != predict_iskey(arg, "rf")) decompose = LIBXS_PREDICT_RF;
      else if (0 != predict_iskey(arg, "hknn")) decompose = LIBXS_PREDICT_HKNN;
      else if (0 != predict_iskey(arg, "knn")) decompose = LIBXS_PREDICT_RAW;
      else if (0 != predict_iskey(arg, "xgb")) use_xgb = 1;
      else if (0 != predict_keyval(arg, "compress", 0.9, &quality)
        || 0 != predict_keyval(arg, "consist", 0.9, &consistency)
        || 0 != predict_keyval(arg, "quantile", 0.1, &quantile)
        || 0 != predict_keyval(arg, "smooth", -1.0, &smooth)
        || 0 != predict_keyval(arg, "trees", 0.0, &trees))
      {
        /* the keyword that matched has already assigned its own value */
      }
      else if (npos < (int)(sizeof(positional) / sizeof(*positional))) {
        positional[npos++] = arg;
      }
      else {
        fprintf(stderr, "Ignored extra argument \"%s\"\n", arg);
      }
    }
    filename = (0 < npos) ? positional[0] : NULL;
    /* the split marks that share of the entries as trained: above one it wrote
     * past the marks, and at zero or below it trained on a single entry */
    if (!(0 < eval_fraction && 1 >= eval_fraction)) {
      fprintf(stderr, "Validation fraction %g is outside (0, 1].\n",
        eval_fraction);
      filename = NULL;
    }
    modelfile = (1 < npos) ? positional[1] : NULL;
    confidence_prefix = (2 < npos) ? positional[2] : NULL;
  }
  { static char modelpath[512];
    if (NULL == modelfile && NULL != filename) {
      const char* sep = strrchr(filename, '/');
      const char* base = (NULL != sep) ? (sep + 1) : filename;
      const char* dot = strrchr(base, '.');
      size_t len = (NULL != dot) ? (size_t)(dot - base) : strlen(base);
      if (len >= sizeof(modelpath) - 4) len = sizeof(modelpath) - 5;
      memcpy(modelpath, base, len);
      memcpy(modelpath + len, ".bin", 5);
      modelfile = modelpath;
    }
  }
  if (NULL == filename) {
    fprintf(stdout,
      "Usage: %s [fraction] [auto|cat|compress[Q]|consist[C]|interp|quantile[Q]|rf|hknn|knn|smooth[A]|trees[N]|xgb]"
      " [-N] <csvfile> [modelfile [confidence-prefix]]\n"
      "  fraction: validation split 0..1 for quality report (default: 0.8)\n"
      "  auto:     auto-detect mode per output (default)\n"
      "  cat:      force categorical (kNN) for all outputs\n"
      "  compress: drop predictable entries (Q: threshold, default 0.9)\n"
      "  consist:  round-trip consistency penalty (C: 0..1, default 0.9)\n"
      "  interp:   force interpolation for all outputs\n"
      "  mix:      draw the validation split by co-prime stride rather than\n"
      "            as a prefix (a CSV sorted by shape otherwise makes the\n"
      "            held-out part systematically larger shapes)\n"
      "  quantile: prediction intervals (Q: level 0..0.5, default 0.1)\n"
      "  rf:       Random Forest classification\n"
      "  hknn:     hierarchical kNN (Fisher-guided partition)\n"
      "  knn:      plain kNN; without rf, hknn or knn the build chooses by trial\n"
      "  smooth:   multi-cluster blending (A: radius or -1=auto, default: auto)\n"
      "  trees:    trees per output of a forest, named or chosen by trial (N, default: 64)\n"
      "  xgb:      also train XGBoost on the same split and compare\n"

      "  -N: max polynomial order (default: 0 = auto)\n"
      "  confidence-prefix: optional prefix for saved-model confidence maps\n"
      "  Trains on all entries, saves the model, and reports\n"
      "  quality on a held-out validation set.\n"
      "  HOLDOUT=file evaluates the saved model against an explicit test CSV\n"
      "    instead of fitting an internal validation model.\n"
      "  DUMP=file exports predictions; DUMP_ALL=1 includes constant parameters.\n",
      argv[0]);
  }
#if !defined(__XGBOOST)
  else if (0 != use_xgb) {
    fprintf(stderr, "Requested xgb but this binary was built without XGBoost:"
      " set XGBOOST_ROOT, or install the pkg-config module.\n");
  }
#endif
  else {
    libxs_predict_t* source = libxs_predict_create(NINPUTS, NOUTPUTS);
    if (NULL != source) {
      const int ntotal = libxs_predict_load_csv(source, filename, NULL,
        input_names, output_names, NULL, 0, NULL);
      if (0 < ntotal) {
        libxs_predict_t* model = libxs_predict_create(NINPUTS, NOUTPUTS);
        fprintf(stdout, "Loaded %d entries from %s\n", ntotal, filename);
        confidence_select(source, ntotal);
        if (NULL != model) {
          libxs_timer_tick_t tick;
          int i, build_ok = EXIT_FAILURE, validation_ok = EXIT_SUCCESS;
          double inputs[NINPUTS], outputs[NOUTPUTS], dt_build;
          libxs_predict_set_mode(model, mode);
          libxs_predict_set_decompose(model, decompose);
          /* the plain vote reads as many neighbours as each parameter is found to need */
          if (LIBXS_PREDICT_RAW == decompose) libxs_predict_set_neighbors(model, -1);
          if (0.0 != smooth) libxs_predict_set_smooth(model, smooth);
          if (0.0 != consistency) libxs_predict_set_consistency(model, consistency);
          if (0 < trees) libxs_predict_set_forest(model, (int)trees, 0);
          if (0.0 != quantile) libxs_predict_set_quantile(model, quantile);
          for (i = 0; i < ntotal; ++i) {
            libxs_predict_get(source, i, inputs, outputs);
            libxs_predict_push(NULL, model, inputs, outputs);
          }
          tick = libxs_timer_tick();
#if defined(_OPENMP)
#         pragma omp parallel
          { const int br = libxs_predict_build_task(model, 0, order_arg,
              quality, omp_get_thread_num(), omp_get_num_threads());
            if (0 == omp_get_thread_num()) build_ok = br;
          }
#else
          build_ok = libxs_predict_build_task(model, 0, order_arg,
            quality, 0, 1); /* one task: no rendezvous to hold */
#endif
          dt_build = libxs_timer_duration(tick, libxs_timer_tick());
          if (EXIT_SUCCESS == build_ok) {
            { libxs_predict_query_t qi;
              memset(&qi, 0, sizeof(qi));
              libxs_predict_query(model, &qi);
              fprintf(stdout, "Decomposition: %s (%s)\n",
                mode_name(qi.decompose),
                (LIBXS_PREDICT_AUTO_DECOMPOSE == decompose)
                  ? "selected at build" : "requested");
              fprintf(stdout, "Built: %d clusters, %.1fx compression, order=%d"
                " (%d entries, %.2f s)\n", qi.nclusters, qi.compression,
                qi.order, qi.nentries, dt_build);
              fprintf(stdout, "Reach: %d further clusters\n", qi.reach);
            }
            if (NULL != holdout && '\0' != *holdout) {
              const int ntest = libxs_predict_load_csv(source, holdout, NULL,
                input_names, output_names, NULL, 0, NULL);
              if (0 < ntest) {
                char* trained = (char*)calloc((size_t)ntotal + ntest, 1);
                if (NULL != trained) {
                  memset(trained, 1, (size_t)ntotal);
                  fprintf(stdout, "Explicit holdout: %d training, %d test entries\n",
                    ntotal, ntest);
                  validation_ok = evaluate(model, source, ntotal + ntest, trained, use_xgb,
                    quantile);
                  free(trained);
                }
                else {
                  fprintf(stderr, "Failed to allocate explicit holdout marks\n");
                  validation_ok = EXIT_FAILURE;
                }
              }
              else {
                fprintf(stderr, "Failed to load holdout entries from %s\n", holdout);
                validation_ok = EXIT_FAILURE;
              }
            }
            else { const int nval = LIBXS_MAX(
                (int)(ntotal * eval_fraction + 0.5), 1);
              libxs_predict_t* val_model =
                libxs_predict_create(NINPUTS, NOUTPUTS);
              char* trained = (char*)calloc((size_t)ntotal, 1);
              if (NULL != val_model && NULL != trained) {
                double vi[NINPUTS], vo[NOUTPUTS];
                libxs_predict_set_mode(val_model, mode);
                libxs_predict_set_decompose(val_model, decompose);
                if (LIBXS_PREDICT_RAW == decompose) libxs_predict_set_neighbors(val_model, -1);
                if (0.0 != smooth) libxs_predict_set_smooth(val_model, smooth);
                if (0.0 != consistency) {
                  libxs_predict_set_consistency(val_model, consistency);
                }
                if (0 < trees) libxs_predict_set_forest(val_model, (int)trees, 0);
                /* the validation model mirrors the deployed one, intervals
                 * included: without this the quantile option reached only the
                 * model that is saved and never the one that is read back */
                if (0.0 != quantile) {
                  libxs_predict_set_quantile(val_model, quantile);
                }
                if (0 != shuffle_split) {
                  const size_t co = libxs_coprime2((size_t)ntotal);
                  for (i = 0; i < nval; ++i) {
                    trained[LIBXS_SHUFFLE_INDEX(i, ntotal, co, 0)] = 1;
                  }
                }
                else {
                  for (i = 0; i < nval; ++i) trained[i] = 1;
                }
                for (i = 0; i < ntotal; ++i) {
                  if (0 != trained[i]) {
                    libxs_predict_get(source, i, vi, vo);
                    libxs_predict_push(NULL, val_model, vi, vo);
                  }
                }
                if (EXIT_SUCCESS == libxs_predict_build(
                  val_model, 0, order_arg, quality))
                {
                  validation_ok = evaluate(val_model, source, ntotal, trained, use_xgb,
                    quantile);
                }
                else {
                  fprintf(stderr, "Failed to build validation model\n");
                  validation_ok = EXIT_FAILURE;
                }
              }
              else {
                fprintf(stderr, "Failed to allocate validation model\n");
                validation_ok = EXIT_FAILURE;
              }
              libxs_predict_destroy(val_model);
              free(trained);
            }
            /* the deployed model is built from every row, so it is saved even
             * where the validation model (a part of them) could not be scored */
            if (EXIT_SUCCESS != validation_ok) {
              fprintf(stderr, "Validation failed, saving the model anyway\n");
            }
            { size_t size = 0;
              void* buffer;
              libxs_predict_save(model, NULL, &size);
              buffer = malloc(size);
              if (NULL != buffer) {
                if (EXIT_SUCCESS == libxs_predict_save(model, buffer, &size)) {
                  FILE* out = fopen(modelfile, "wb");
                  if (NULL != out) {
                    const size_t written = fwrite(buffer, 1, size, out);
                    const int closed = fclose(out);
                    if (size == written && 0 == closed) {
                      fprintf(stdout, "Saved model to %s (%lu bytes)\n",
                        modelfile, (unsigned long)size);
                      /* the exit code still reports a failed validation */
                      if ((NULL == confidence_prefix || EXIT_SUCCESS ==
                        write_confidence_maps(confidence_prefix, buffer, size,
                          source, ntotal)) && EXIT_SUCCESS == validation_ok)
                      {
                        result = EXIT_SUCCESS;
                      }
                    }
                    else {
                      fprintf(stderr, "Failed to write model %s\n", modelfile);
                    }
                  }
                  else {
                    fprintf(stderr, "Failed to open model %s\n", modelfile);
                  }
                }
                free(buffer);
              }
            }
          }
          libxs_predict_destroy(model);
        }
      }
      else {
        fprintf(stderr, "Failed to load entries from %s\n", filename);
      }
      libxs_predict_destroy(source);
    }
  }

  libxs_finalize();

  return result;
}


/**
 * Confidence thresholds to report, from GATE (comma separated). The first
 * drives the gated table; more than one adds a sweep, because precision at one
 * threshold is a single point on a curve and two modes rarely sit at the same
 * coverage there.
 */
static int gate_list(double gates[], int capacity)
{
  const char* const env = getenv("GATE");
  int result = 0;
  if (NULL != env && '\0' != *env) {
    int len = 0;
    const char* token = libxs_strtoken(env, ",", result, &len);
    while (NULL != token && result < capacity) {
      gates[result++] = atof(token);
      token = libxs_strtoken(env, ",", result, &len);
    }
  }
  /* a vote majority, the operating point the gated tables report at; a deployment sets its own */
  if (0 == result) {
    gates[0] = 0.5;
    result = 1;
  }
  return result;
}


static void confidence_select(const libxs_predict_t* source, int ntotal)
{
  const char* const all = getenv("DUMP_ALL");
  int j, i;
  nconfidence = 0;
  for (j = 0; j < NPARAM; ++j) {
    double first = 0, outputs[NOUTPUTS];
    int varies = 0;
    for (i = 0; i < ntotal && 0 == varies; ++i) {
      libxs_predict_get(source, i, NULL, outputs);
      if (0 == i) first = outputs[j];
      else if (outputs[j] != first) varies = 1;
    }
    if (0 != varies || (NULL != all && 0 != atoi(all))) {
      confidence_outputs[nconfidence++] = j;
    }
  }
}


static const char* mode_name(int decompose)
{
  static const char* names[] = { "RAW", "SPREAD", "PCA", "SETDIFF", "FISHER",
    "RF", "hKNN" };
  return (0 <= decompose && 7 > decompose) ? names[decompose] : "?";
}


/**
 * Exchanges two rows of a fit set, inputs and outputs together. The rotation
 * needs the row under test at the end so the fit is a prefix; swapping back
 * restores the order, which keeps the set identical across folds rather than
 * accumulating a permutation that would make one fold's fit depend on the last.
 */
LIBXS_INLINE void internal_params_swap(double* fin, double* fout, int a, int b)
{
  if (a != b) {
    double tmp;
    int c;
    for (c = 0; c < NINPUTS; ++c) {
      tmp = fin[(size_t)a * NINPUTS + c];
      fin[(size_t)a * NINPUTS + c] = fin[(size_t)b * NINPUTS + c];
      fin[(size_t)b * NINPUTS + c] = tmp;
    }
    for (c = 0; c < NOUTPUTS; ++c) {
      tmp = fout[(size_t)a * NOUTPUTS + c];
      fout[(size_t)a * NOUTPUTS + c] = fout[(size_t)b * NOUTPUTS + c];
      fout[(size_t)b * NOUTPUTS + c] = tmp;
    }
  }
}


static int evaluate(libxs_predict_t* model,
  const libxs_predict_t* reference, int ntotal, const char trained[],
  int use_xgb, double quantile_level)
{
  int result = EXIT_FAILURE;
#if defined(__XGBOOST)
  /* read only by the comparison below, which is what carries our coverage over
   * to it; without XGBoost nothing reads it and filling it is dead work */
  double novel_cov[NPARAM];
#endif
  double* all_inputs = (double*)malloc((size_t)ntotal * NINPUTS * sizeof(double));
  double* all_predicted = (double*)malloc((size_t)ntotal * NOUTPUTS * sizeof(double));
  LIBXS_UNUSED(use_xgb);
  if (NULL != all_inputs && NULL != all_predicted) {
    double maxerr[NOUTPUTS] = { 0 }, sumerr[NOUTPUTS] = { 0 };
    int interp[NOUTPUTS];
    libxs_timer_tick_t tick;
    double dt_eval;
    int i, j, nperf = 0;
    result = EXIT_SUCCESS;
    memset(interp, 0, sizeof(interp));
    for (i = 0; i < ntotal; ++i) {
      double e[NOUTPUTS];
      libxs_predict_get(reference, i, all_inputs + (size_t)i * NINPUTS, e);
      /* zero is withheld, not a shape that achieved nothing */
      if (0 < e[PERF_OUTPUT]) ++nperf;
    }
    tick = libxs_timer_tick();
#if defined(_OPENMP)
#   pragma omp parallel
    { const int tid = omp_get_thread_num(), ntasks = omp_get_num_threads();
      libxs_predict_eval_batch_task(model, all_inputs, all_predicted,
        ntotal, 1, tid, ntasks);
    }
#else
    libxs_predict_eval_batch(model, all_inputs, all_predicted, ntotal, 1);
#endif
    dt_eval = libxs_timer_duration(tick, libxs_timer_tick());
    for (i = 0; i < ntotal; ++i) {
      double expected[NOUTPUTS];
      libxs_predict_get(reference, i, NULL, expected);
      for (j = 0; j < NOUTPUTS; ++j) {
        const double err = LIBXS_DELTA(
          all_predicted[(size_t)i * NOUTPUTS + j], expected[j]);
        sumerr[j] += err;
        if (err > maxerr[j]) maxerr[j] = err;
      }
    }
    fprintf(stdout, "Validation (%d samples):\n", ntotal);
    fprintf(stdout, "  param     avg-err   max-err\n");
    for (j = 0; j < NOUTPUTS; ++j) {
      int len = 0;
      const char* name;
      /* a withheld column predicts the zero it was given, which is not a result */
      if (PERF_OUTPUT == j && 0 == nperf) continue;
      name = libxs_strtoken(output_names, ",", j, &len);
      fprintf(stdout, "  %-6.*s  %9.2e %9.2e\n",
        len, name,
        (0 < ntotal) ? (sumerr[j] / ntotal) : 0.0, maxerr[j]);
    }
    if (0 < nperf) {
      fprintf(stdout, "  GFLOPS is a throughput, not a parameter: its error is"
        " absolute and says\n  whether tuning a shape is worth the run"
        " (%d of %d shapes publish it)\n", nperf, ntotal);
    }
    fprintf(stdout, "Eval: %d queries (%.2f s)\n", ntotal, dt_eval);
    /**
     * carried out of the gate block so the XGBoost comparison below can be read
     * at the coverage this model actually reached, not at the same gate value
     */
#if defined(__XGBOOST)
    for (j = 0; j < NPARAM; ++j) novel_cov[j] = -1.0;
#endif
    { const int nconf = nconfidence;
      /* the list is taken in full: a capacity below it drops the high gates
       * silently, and the sweep then stops where the evidence starts */
      double gates[16];
      const int ngates = gate_list(gates, 16);
      const double threshold = gates[0];  /* captured before the sweep order */
      double* swconf = (double*)malloc((size_t)ntotal * nconf * sizeof(double));
      char* swok = (char*)malloc((size_t)ntotal * nconf);
      int gated_correct[NPARAM] = {0}, gated_wrong[NPARAM] = {0}, deferred[NPARAM] = {0};
      int split_acted[NPARAM][2], split_correct[NPARAM][2], split_n[2];
      int calib[NPARAM], ncalib = 0, ci;
      const char* score;
      /* every query's answer and gate score (DUMP), for curves the tables above summarize */
      const char* const dumpname = getenv("DUMP");
      FILE* const dump = (NULL != dumpname && '\0' != *dumpname) ? fopen(dumpname, "w") : NULL;
      /* A shape counts once in the tables above whatever it is worth. These
       * weigh it by the throughput its tuned parameters reached, which is the
       * number a deployment feels: a miss on the widest shape and a miss on the
       * narrowest are the same miss only when nothing is at stake. */
      double wtotal = 0, wacted[NPARAM], wcorrect[NPARAM], wexact = 0;
      int nexact = 0, nweighed = 0;
      /**
       * Empirical coverage of the prediction interval, split the way the gated
       * precision is. An attested entry's own value sits in its neighbourhood
       * AND carries the largest distance weight, so a central band of any width
       * contains it: coverage over the attested part approaches one whatever the
       * level asked for, and an aggregate over both is a weighted average of that
       * and the number that means something. Measured together it reads 16% or
       * 98% for the same nominal 80%, depending only on the split.
       */
      double iwidth[NOUTPUTS][2];
      int icovered[NOUTPUTS][2], iseen[2];
      if (NULL != dumpname && '\0' != *dumpname && NULL == dump) {
        fprintf(stderr, "Failed to open prediction dump %s\n", dumpname);
        result = EXIT_FAILURE;
      }
      memset(split_acted, 0, sizeof(split_acted));
      memset(split_correct, 0, sizeof(split_correct));
      memset(icovered, 0, sizeof(icovered));
      memset(iwidth, 0, sizeof(iwidth));
      iseen[0] = iseen[1] = 0;
      split_n[0] = split_n[1] = 0;
      /* A gate is read against a scale, and the native confidence has its own:
       * the curve turns it into a rate so the threshold means what it says.
       * The curve is fitted per output, so whether one exists is asked per
       * output rather than once for the model. */
      for (ci = 0; ci < nconf; ++ci) {
        double probe = 0.5;
        calib[ci] = (EXIT_SUCCESS == libxs_predict_probability(model,
          confidence_outputs[ci], 0.5, &probe));
        ncalib += calib[ci];
      }
      score = (0 == ncalib) ? "confidence"
        : ((nconf == ncalib) ? "probability" : "mixed");
      for (ci = 0; ci < nconf; ++ci) wacted[ci] = wcorrect[ci] = 0.0;
      if (NULL != dump) {
        fprintf(dump, "novel");
        for (j = 0; j < NINPUTS; ++j) {
          int len = 0;
          const char* const name = libxs_strtoken(input_names, ",", j, &len);
          fprintf(dump, " %.*s", len, name);
        }
        for (ci = 0; ci < nconf; ++ci) {
          int len = 0;
          const char* const name = libxs_strtoken(output_names, ",",
            confidence_outputs[ci], &len);
          fprintf(dump, " %.*s_t %.*s_p %.*s_s", len, name, len, name, len, name);
        }
        fprintf(dump, "\n");
      }
      /* the sweep is a curve and reads in order; the threshold above is already
       * taken, so sorting here lets the headline gate be named first */
      for (i = 1; i < ngates; ++i) {
        const double v = gates[i];
        int k = i - 1;
        while (0 <= k && gates[k] > v) {
          gates[k + 1] = gates[k];
          --k;
        }
        gates[k + 1] = v;
      }
      for (i = 0; i < ntotal; ++i) {
        /**
         * An entry the model was built from is recalled, not predicted.  The
         * split separates the two so a mechanism cannot be credited for moving
         * only the attested bucket.
         */
        const int novel = (0 == trained[i]) ? 1 : 0;
        double expected[NOUTPUTS];
        libxs_predict_info_t info;
        libxs_predict_eval(NULL, model,
          all_inputs + (size_t)i * NINPUTS, NULL, &info, 1);
        libxs_predict_get(reference, i, NULL, expected);
        if (NULL != dump) {
          fprintf(dump, "%d", novel);
          for (j = 0; j < NINPUTS; ++j) {
            fprintf(dump, " %g", all_inputs[(size_t)i * NINPUTS + j]);
          }
        }
        ++split_n[novel];
        { const double w = expected[PERF_OUTPUT];
          if (0 < w) {
            int allmatch = 1;
            for (j = 0; j < NPARAM; ++j) {
              if (NULL == info.values
                || LIBXS_ROUNDX(int, info.values[j]) != (int)expected[j])
              {
                allmatch = 0;
                break;
              }
            }
            wtotal += w;
            ++nweighed;
            if (0 != allmatch) {
              wexact += w;
              ++nexact;
            }
          }
        }
        if (NULL != info.interpolated) {
          for (j = 0; j < NOUTPUTS; ++j) {
            if (0 != info.interpolated[j]) ++interp[j];
          }
        }
        if (NULL != info.lower && NULL != info.upper) {
          ++iseen[novel];
          for (j = 0; j < NOUTPUTS; ++j) {
            iwidth[j][novel] += info.upper[j] - info.lower[j];
            if (expected[j] >= info.lower[j] && expected[j] <= info.upper[j]) {
              ++icovered[j][novel];
            }
          }
        }
        for (ci = 0; ci < nconf; ++ci) {
          const int oi = confidence_outputs[ci];
          double conf = (NULL != info.confidence) ? info.confidence[oi] : 0.0;
          if (0 != calib[ci]) {
            libxs_predict_probability(model, oi, conf, &conf);
          }
          if (NULL != dump) {
            fprintf(dump, " %d %d %.6f", (int)expected[oi], (NULL != info.values)
              ? LIBXS_ROUNDX(int, info.values[oi]) : (int)expected[oi] - 1, conf);
          }
          if (NULL != swconf && NULL != swok) {
            swconf[(size_t)i * nconf + ci] = conf;
            swok[(size_t)i * nconf + ci] = (char)((NULL != info.values
              && LIBXS_ROUNDX(int, info.values[oi]) == (int)expected[oi])
                ? 1 : 0);
          }
          if (NULL != info.confidence && conf >= threshold) {
            const int ok = (NULL != info.values
              && LIBXS_ROUNDX(int, info.values[oi]) == (int)expected[oi]);
            if (0 < expected[PERF_OUTPUT]) {
              wacted[ci] += expected[PERF_OUTPUT];
              if (0 != ok) wcorrect[ci] += expected[PERF_OUTPUT];
            }
            ++split_acted[ci][novel];
            if (0 != ok) {
              ++gated_correct[ci];
              ++split_correct[ci][novel];
            }
            else {
              ++gated_wrong[ci];
            }
          }
          else {
            ++deferred[ci];
          }
        }
        if (NULL != dump) fprintf(dump, "\n");
      }
      if (NULL != dump) {
        const int failed = ferror(dump);
        const int closed = fclose(dump);
        if (0 != failed || 0 != closed) {
          fprintf(stderr, "Failed to write prediction dump %s\n", dumpname);
          result = EXIT_FAILURE;
        }
      }
      if (0 < iseen[0] + iseen[1]) {
        libxs_predict_query_t iq;
        memset(&iq, 0, sizeof(iq));
        libxs_predict_query(model, &iq);
        /* The neighbour count is reported when the model holds one, because it
         * bounds what a nominal can express; it is resolved per cluster and not
         * stored unless a count was requested, and "derived" says so rather than
         * printing a zero that reads as none. */
        if (0 < iq.neighbors) {
          fprintf(stdout, "Prediction intervals (nominal %.1f%%, k=%d), attested"
            " %d | novel %d:\n", 100.0 * (1.0 - 2.0 * quantile_level),
            iq.neighbors, iseen[0], iseen[1]);
        }
        else {
          fprintf(stdout, "Prediction intervals (nominal %.1f%%, k derived),"
            " attested %d | novel %d:\n",
            100.0 * (1.0 - 2.0 * quantile_level), iseen[0], iseen[1]);
        }
        fprintf(stdout, "  param   kind  attested-cov  novel-cov  novel-width\n");
        for (j = 0; j < NOUTPUTS; ++j) {
          int len = 0;
          const char* name;
          const char* kind;
          if (PERF_OUTPUT == j && 0 == nperf) continue;
          name = libxs_strtoken(output_names, ",", j, &len);
          /**
           * How the output is answered, which is not the same question as what it
           * is: a throughput answered by the vote is continuous data read off
           * observed values. The label reports the mechanism and nothing more,
           * because coverage is not a property of it - the half-widths are scaled
           * by the reciprocal of the confidence and then taken against a
           * parametric term, so they are continuous whichever way the value came.
           * An output constant in the corpus is the case worth separating,
           * because it covers everything with a point.
           */
          if (0 < iseen[1] && 0 == iwidth[j][1]) kind = "const";
          else kind = (2 * interp[j] < ntotal) ? "vote" : "interp";
          fprintf(stdout, "  %-6.*s  %-5s      %6.1f%%    %6.1f%%    %10.3e\n",
            len, name, kind,
            (0 < iseen[0]) ? 100.0 * icovered[j][0] / iseen[0] : 0.0,
            (0 < iseen[1]) ? 100.0 * icovered[j][1] / iseen[1] : 0.0,
            (0 < iseen[1]) ? iwidth[j][1] / iseen[1] : 0.0);
        }
        /* Attested coverage is the control, not a result: it reports how often
         * an entry the model holds falls inside a band centred on itself. */
        fprintf(stdout, "  novel-cov is the calibration; attested-cov approaches"
          " 100%% by construction, and\n  a const output covers everything with a"
          " point\n");
        /**
         * What the conformal correction is worth, measured rather than assumed.
         *
         * Leave one out: the correction is fitted on every novel row but one and
         * read on the one left out, rotating through all of them. Halving the set
         * instead fits on half and measures on half, which throws away both - and
         * fitting and reading the same rows is worse still, because a correction
         * covers what it was fitted on by construction, the mistake the attested
         * column above exists to illustrate.
         *
         * The model keeps the fit from ALL of them: the rotation is how coverage
         * is measured honestly, not how the correction a caller gets is made.
         */
        if (0 < quantile_level && 1 < iseen[1]) {
          const int nnov = split_n[1];
          double* fin = (double*)malloc((size_t)nnov * NINPUTS * sizeof(double));
          double* fout = (double*)malloc((size_t)nnov * NOUTPUTS * sizeof(double));
          int* which = (int*)malloc((size_t)nnov * sizeof(int));
          if (NULL != fin && NULL != fout && NULL != which) {
            int nnovel = 0, k;
            for (i = 0; i < ntotal; ++i) {
              if (0 == trained[i]) {
                double e[NOUTPUTS];
                libxs_predict_get(reference, i, NULL, e);
                memcpy(fin + (size_t)nnovel * NINPUTS,
                  all_inputs + (size_t)i * NINPUTS, NINPUTS * sizeof(double));
                memcpy(fout + (size_t)nnovel * NOUTPUTS, e,
                  NOUTPUTS * sizeof(double));
                which[nnovel++] = i;
              }
            }
            if (1 < nnovel) {
              int raw[NOUTPUTS], cal[NOUTPUTS], nread = 0;
              memset(raw, 0, sizeof(raw));
              memset(cal, 0, sizeof(cal));
              for (k = 0; k < nnovel; ++k) {
                double e[NOUTPUTS];
                libxs_predict_info_t info;
                /* the row under test goes last, so the fit is the first n-1 and
                 * no copy of the set is needed per rotation */
                internal_params_swap(fin, fout, k, nnovel - 1);
                if (EXIT_SUCCESS != libxs_predict_recalibrate_interval(
                  model, fin, fout, nnovel - 1))
                {
                  internal_params_swap(fin, fout, k, nnovel - 1);
                  continue;
                }
                libxs_predict_eval(NULL, model,
                  all_inputs + (size_t)which[k] * NINPUTS, NULL, &info, 1);
                libxs_predict_get(reference, which[k], NULL, e);
                internal_params_swap(fin, fout, k, nnovel - 1);
                if (NULL == info.lower || NULL == info.upper) continue;
                ++nread;
                for (j = 0; j < NOUTPUTS; ++j) {
                  double lo = info.lower[j], hi = info.upper[j];
                  if (e[j] >= lo && e[j] <= hi) ++raw[j];
                  libxs_predict_interval(model, j, lo, hi, &lo, &hi);
                  if (e[j] >= lo && e[j] <= hi) ++cal[j];
                }
              }
              /* what the model carries away is fitted on every one of them */
              LIBXS_EXPECT(EXIT_SUCCESS == libxs_predict_recalibrate_interval(
                model, fin, fout, nnovel));
              if (0 < nread) {
                fprintf(stdout, "Conformal correction (leave-one-out over %d"
                  " novel rows, %d fitted per fold):\n", nread, nnovel - 1);
                fprintf(stdout, "  param   raw-cov  conformal-cov\n");
                for (j = 0; j < NOUTPUTS; ++j) {
                  int len = 0;
                  const char* name;
                  if (PERF_OUTPUT == j && 0 == nperf) continue;
                  name = libxs_strtoken(output_names, ",", j, &len);
                  fprintf(stdout, "  %-6.*s   %6.1f%%   %6.1f%%\n", len, name,
                    100.0 * raw[j] / nread, 100.0 * cal[j] / nread);
                }
              }
            }
          }
          free(which);
          free(fout);
          free(fin);
        }
        /* A level tighter than one neighbour's share of the weight cannot move
         * either edge, so it is the neighbour range under another name. */
        if (0 < iq.neighbors && quantile_level < 1.0 / iq.neighbors) {
          fprintf(stdout, "  nominal is tighter than %d neighbours can express"
            " (needs level >= %.3f): the edges are the neighbour range\n",
            iq.neighbors, 1.0 / iq.neighbors);
        }
      }
      fprintf(stdout, "Gated deployment (%s threshold=%.1f):\n", score,
        threshold);
      fprintf(stdout,
        "  param  correct  wrong  deferred  coverage  precision\n");
      for (ci = 0; ci < nconf; ++ci) {
        const int oi = confidence_outputs[ci];
        const int acted = gated_correct[ci] + gated_wrong[ci];
        int len = 0;
        const char* name = libxs_strtoken(output_names, ",", oi, &len);
        fprintf(stdout, "  %-4.*s  %5d  %5d  %5d     %5.1f%%    %5.1f%%\n",
          len, name, gated_correct[ci], gated_wrong[ci], deferred[ci],
          (ntotal > 0) ? 100.0 * acted / ntotal : 0.0,
          (acted > 0) ? 100.0 * gated_correct[ci] / acted : 100.0);
      }
      if (1 < ngates && NULL != swconf && NULL != swok) {
        int gi;
        fprintf(stdout, "Gate sweep over %s (coverage%% / precision%%):\n",
          score);
        fprintf(stdout, "  param ");
        for (gi = 0; gi < ngates; ++gi) fprintf(stdout, "  %11.2f", gates[gi]);
        fprintf(stdout, "\n");
        for (ci = 0; ci < nconf; ++ci) {
          const int oi = confidence_outputs[ci];
          int len = 0;
          const char* name = libxs_strtoken(output_names, ",", oi, &len);
          fprintf(stdout, "  %-4.*s ", len, name);
          for (gi = 0; gi < ngates; ++gi) {
            int acted = 0, ok = 0;
            for (i = 0; i < ntotal; ++i) {
              if (swconf[(size_t)i * nconf + ci] >= gates[gi]) {
                ++acted;
                if (0 != swok[(size_t)i * nconf + ci]) ++ok;
              }
            }
            fprintf(stdout, "  %5.1f/%5.1f",
              (0 < ntotal) ? 100.0 * acted / ntotal : 0.0,
              (0 < acted) ? 100.0 * ok / acted : 100.0);
          }
          fprintf(stdout, "\n");
        }
      }
      free(swok);
      free(swconf);
      if (0 < wtotal) {
        /**
         * The same gate, weighed by what each shape is worth rather than by the
         * count of shapes. Config-exact is the whole parameter vector, not one
         * parameter of it: a kernel is built from all of them, so only a shape
         * that reproduces every one inherits the throughput its tuned
         * parameters reached. That makes its share a LOWER BOUND on what the
         * prediction retains - a differing parameter set may still perform
         * identically, and this file cannot say, because it holds the
         * throughput of the tuned parameters alone.
         */
        fprintf(stdout, "Throughput-weighted (%d shapes, %.0f GFLOPS"
          " published):\n", nweighed, wtotal);
        fprintf(stdout, "  param  coverage  precision\n");
        for (ci = 0; ci < nconf; ++ci) {
          const int oi = confidence_outputs[ci];
          int len = 0;
          const char* name = libxs_strtoken(output_names, ",", oi, &len);
          fprintf(stdout, "  %-4.*s    %5.1f%%     %5.1f%%\n", len, name,
            100.0 * wacted[ci] / wtotal,
            (0 < wacted[ci]) ? 100.0 * wcorrect[ci] / wacted[ci] : 100.0);
        }
        fprintf(stdout, "  Config-exact: %d of %d shapes (%.1f%%), %.1f%% of"
          " throughput\n", nexact, nweighed,
          100.0 * nexact / nweighed, 100.0 * wexact / wtotal);
        fprintf(stdout, "  Unretained: %.1f%% of throughput sits on a shape"
          " whose prediction differs\n", 100.0 * (wtotal - wexact) / wtotal);
      }
      fprintf(stdout, "Attested-entry split: attested %d (%.1f%%)"
        " | novel %d (%.1f%%)\n", split_n[0],
        (ntotal > 0) ? 100.0 * split_n[0] / ntotal : 0.0, split_n[1],
        (ntotal > 0) ? 100.0 * split_n[1] / ntotal : 0.0);
      fprintf(stdout,
        "  param  attested-prec  novel-prec  novel-cov\n");
      for (ci = 0; ci < nconf; ++ci) {
        const int oi = confidence_outputs[ci];
        int len = 0;
        const char* name = libxs_strtoken(output_names, ",", oi, &len);
        fprintf(stdout, "  %-4.*s      %6.1f%%       %6.1f%%     %5.1f%%\n",
          len, name,
          (0 < split_acted[ci][0])
            ? 100.0 * split_correct[ci][0] / split_acted[ci][0] : 100.0,
          (0 < split_acted[ci][1])
            ? 100.0 * split_correct[ci][1] / split_acted[ci][1] : 100.0,
          (0 < split_n[1]) ? 100.0 * split_acted[ci][1] / split_n[1] : 0.0);
#if defined(__XGBOOST)
        novel_cov[ci] = (0 < split_n[1])
          ? ((double)split_acted[ci][1] / split_n[1]) : 0.0;
#endif
      }
    }
#if defined(__XGBOOST)
    if (0 != use_xgb) {
      double* xgb_predicted = (double*)malloc(
        (size_t)ntotal * NOUTPUTS * sizeof(double));
      double* xgb_conf = (double*)malloc(
        (size_t)ntotal * NOUTPUTS * sizeof(double));
      int classify[NOUTPUTS], task[NOUTPUTS];
      for (j = 0; j < NOUTPUTS; ++j) {
        classify[j] = (2 * interp[j] < ntotal) ? 1 : 0;
      }
      if (NULL != xgb_predicted && NULL != xgb_conf
        && EXIT_SUCCESS == predict_xgb(reference,
          ntotal, NINPUTS, NOUTPUTS, trained, 0, ntotal, classify,
          xgb_predicted, xgb_conf, task, NULL, NULL))
      {
        double lsum[NOUTPUTS], xsum[NOUTPUTS];
        int lhit[NOUTPUTS], xhit[NOUTPUTS], nnovel = 0;
        memset(lsum, 0, sizeof(lsum));
        memset(xsum, 0, sizeof(xsum));
        memset(lhit, 0, sizeof(lhit));
        memset(xhit, 0, sizeof(xhit));
        for (i = 0; i < ntotal; ++i) {
          if (0 == trained[i]) {
            double expected[NOUTPUTS];
            libxs_predict_get(reference, i, NULL, expected);
            ++nnovel;
            for (j = 0; j < NOUTPUTS; ++j) {
              const double lval = all_predicted[(size_t)i * NOUTPUTS + j];
              const double xval = xgb_predicted[(size_t)i * NOUTPUTS + j];
              const int label = LIBXS_ROUNDX(int, expected[j]);
              lsum[j] += LIBXS_DELTA(lval, expected[j]);
              xsum[j] += LIBXS_DELTA(xval, expected[j]);
              if (LIBXS_ROUNDX(int, lval) == label) ++lhit[j];
              if (LIBXS_ROUNDX(int, xval) == label) ++xhit[j];
            }
          }
        }
        fprintf(stdout, "XGBoost head-to-head on %d novel entries"
          " (rounds=%i, depth=%i, eta=%g):\n", nnovel,
          predict_xgb_geti("XGB_ROUNDS", 200),
          predict_xgb_geti("XGB_DEPTH", 6),
          predict_xgb_getd("XGB_ETA", 0.1));
        fprintf(stdout, "  param    values  libxs-err   xgb-err"
          "  libxs-exact  xgb-exact\n");
        for (j = 0; j < NOUTPUTS; ++j) {
          int len = 0;
          const char* name;
          char values[16];
          if (PERF_OUTPUT == j && 0 == nperf) continue;
          name = libxs_strtoken(output_names, ",", j, &len);
          if (0 < task[j]) {
            LIBXS_SNPRINTF(values, sizeof(values), "%i", task[j]);
          }
          else {
            LIBXS_SNPRINTF(values, sizeof(values), "reg");
          }
          fprintf(stdout,
            "  %-6.*s  %6s  %9.2e %9.2e      %6.1f%%     %6.1f%%\n",
            len, name, values,
            (0 < nnovel) ? lsum[j] / nnovel : 0.0,
            (0 < nnovel) ? xsum[j] / nnovel : 0.0,
            (0 < nnovel) ? 100.0 * lhit[j] / nnovel : 0.0,
            (0 < nnovel) ? 100.0 * xhit[j] / nnovel : 0.0);
        }
        if (0 == nperf) {
          fprintf(stdout, "  Exact match is a proxy: this CSV carries no"
            " GFLOPS, so a differing\n  parameter that performs identically"
            " counts as a miss for both models.\n");
        }
        else {
          fprintf(stdout, "  Exact match is still a proxy: GFLOPS says what a"
            " shape is worth, not\n  what a differing parameter would have"
            " reached on it.\n");
        }
        /**
         * The same split, the same gate and the same accounting applied to
         * XGBoost's own confidence. Without it the attested/novel collapse is
         * a fact about one model rather than about the corpus: a gate that
         * only recognizes what it was built from would be a property either
         * of the vote fraction or of a held-out set that is genuinely harder,
         * and one column cannot tell those apart.
         */
        { const int xnconf = nconfidence;
          double xgates[8];
          const double threshold = (0 < gate_list(xgates,
            (int)(sizeof(xgates) / sizeof(*xgates)))) ? xgates[0] : 0.9;
          int xacted[NPARAM][2], xcorrect[NPARAM][2], ci;
          memset(xacted, 0, sizeof(xacted));
          memset(xcorrect, 0, sizeof(xcorrect));
          for (i = 0; i < ntotal; ++i) {
            const int novel = (0 == trained[i]) ? 1 : 0;
            double expected[NOUTPUTS];
            libxs_predict_get(reference, i, NULL, expected);
            for (ci = 0; ci < xnconf; ++ci) {
              const int oi = confidence_outputs[ci];
              if (xgb_conf[(size_t)i * NOUTPUTS + oi] >= threshold) {
                const double xval = xgb_predicted[(size_t)i * NOUTPUTS + oi];
                ++xacted[ci][novel];
                if (LIBXS_ROUNDX(int, xval) == LIBXS_ROUNDX(int, expected[oi])) {
                  ++xcorrect[ci][novel];
                }
              }
            }
          }
          fprintf(stdout, "XGBoost under the same gate (>=%.2f) and split:\n",
            threshold);
          fprintf(stdout,
            "  param  attested-prec  novel-prec  novel-cov\n");
          for (ci = 0; ci < xnconf; ++ci) {
            int len = 0;
            const char* name = libxs_strtoken(output_names, ",",
              confidence_outputs[ci], &len);
            fprintf(stdout, "  %-4.*s        %6.1f%%     %6.1f%%     %6.1f%%\n",
              len, name,
              (0 < xacted[ci][0])
                ? 100.0 * xcorrect[ci][0] / xacted[ci][0] : 100.0,
              (0 < xacted[ci][1])
                ? 100.0 * xcorrect[ci][1] / xacted[ci][1] : 100.0,
              (0 < nnovel) ? 100.0 * xacted[ci][1] / nnovel : 0.0);
          }
          /**
           * The same figures read at OUR coverage instead of at our gate. Two
           * models do not put the same meaning behind the same number, so a
           * precision compared at a shared gate is a comparison of two
           * different operating points; the gate that matters is whichever one
           * makes the two act equally often. XGBoost's gate is searched for
           * that coverage per parameter rather than assumed.
           */
          fprintf(stdout, "XGBoost read at OUR novel coverage"
            " (its gate searched per param):\n");
          fprintf(stdout,
            "  param  novel-cov  xgb-gate  xgb-prec\n");
          for (ci = 0; ci < xnconf; ++ci) {
            const int oi = confidence_outputs[ci];
            double best_gate = 1.0, best_delta = 2.0, best_prec = 100.0;
            double best_cov = 0.0;
            int step;
            if (0 > novel_cov[ci]) continue;
            for (step = 0; step <= 100; ++step) {
              const double g = 0.01 * step;
              int acted = 0, correct = 0;
              for (i = 0; i < ntotal; ++i) {
                if (0 == trained[i]
                  && xgb_conf[(size_t)i * NOUTPUTS + oi] >= g)
                {
                  double expected[NOUTPUTS];
                  const double xval = xgb_predicted[(size_t)i * NOUTPUTS + oi];
                  libxs_predict_get(reference, i, NULL, expected);
                  ++acted;
                  if (LIBXS_ROUNDX(int, xval)
                    == LIBXS_ROUNDX(int, expected[oi]))
                  {
                    ++correct;
                  }
                }
              }
              { const double cov = (0 < nnovel)
                  ? ((double)acted / nnovel) : 0.0;
                const double delta = LIBXS_DELTA(cov, novel_cov[ci]);
                if (delta < best_delta) {
                  best_delta = delta;
                  best_gate = g;
                  best_cov = cov;
                  best_prec = (0 < acted) ? (100.0 * correct / acted) : 100.0;
                }
              }
            }
            { int len = 0;
              const char* name = libxs_strtoken(output_names, ",", oi, &len);
              fprintf(stdout, "  %-4.*s     %6.1f%%     %5.2f    %6.1f%%\n",
                len, name, 100.0 * best_cov, best_gate, best_prec);
            }
          }
        }
      }
      free(xgb_conf);
      free(xgb_predicted);
    }
#endif
  }
  if (NULL == all_inputs || NULL == all_predicted) {
    fprintf(stderr, "Failed to allocate validation arrays\n");
  }
  free(all_inputs);
  free(all_predicted);
  return result;
}


/**
 * One view of the cube, as written for both measures: the cube itself, its
 * lowest and mean value over K as MHD, and the two projections as PNG on the
 * [0, 1] scale both measures share.
 */
static int write_projections(const char* prefix, const char* what,
  const float cube[], const float min_k[], const float mean_k[],
  const size_t ext3[], const size_t ext2[])
{
  char filename[1024];
  libxs_mhd_info_t info3 = { 3, 1, LIBXS_DATATYPE_F32, 0 };
  libxs_mhd_info_t info2 = { 2, 1, LIBXS_DATATYPE_F32, 0 };
  libxs_mhd_write_info_t write_info;
  int result;
  memset(&write_info, 0, sizeof(write_info));
  write_info.range[1] = 1.0;
  LIBXS_SNPRINTF(filename, sizeof(filename), "%s%s_cube.mhd", prefix, what);
  result = libxs_mhd_write(filename, NULL, ext3, ext3, &info3, cube, NULL);
  if (EXIT_SUCCESS == result) {
    fprintf(stdout, "Saved confidence cube to %s\n", filename);
    LIBXS_SNPRINTF(filename, sizeof(filename), "%s%s_minK.mhd", prefix, what);
    result = libxs_mhd_write(filename, NULL, ext2, ext2, &info2, min_k, NULL);
  }
  if (EXIT_SUCCESS == result) {
    LIBXS_SNPRINTF(filename, sizeof(filename), "%s%s_meanK.mhd", prefix, what);
    info2.header_size = 0;
    result = libxs_mhd_write(filename, NULL, ext2, ext2, &info2, mean_k, NULL);
  }
  if (EXIT_SUCCESS == result) {
    LIBXS_SNPRINTF(filename, sizeof(filename), "%s%s_minK.png", prefix, what);
    result = libxs_png_write(filename, ext2, NULL, 1, LIBXS_DATATYPE_F32,
      min_k, &write_info);
  }
  if (EXIT_SUCCESS == result) {
    LIBXS_SNPRINTF(filename, sizeof(filename), "%s%s_meanK.png", prefix, what);
    result = libxs_png_write(filename, ext2, NULL, 1, LIBXS_DATATYPE_F32,
      mean_k, &write_info);
  }
  return result;
}


/**
 * Two measures over the min-max cube of the table's shapes: the share of the
 * varying parameters a deployment takes at the gate (prefix_*), and the median
 * of their confidences (prefix_conf_*), the second reading the first rests on.
 */
static int write_confidence_maps(const char* prefix, const void* buffer,
  size_t size, const libxs_predict_t* reference, int ntotal)
{
  libxs_predict_t* model = libxs_predict_load(buffer, size);
  libxs_timer_tick_t tick;
  double inputs[NINPUTS], gates[16];
  const double gate = (0 < gate_list(gates, 16)) ? gates[0] : 0.5;
  float *cube = NULL, *min_k = NULL, *mean_k = NULL;
  float *ccube = NULL, *cmin_k = NULL, *cmean_k = NULL;
  size_t ext3[3], ext2[2], nelements, mi, ni, ki, nm, nn, nk;
  int mmin, nmin, kmin, mmax, nmax, kmax, i;
  int result = EXIT_FAILURE;
  if (NULL != model && 0 < ntotal) {
    libxs_predict_get(reference, 0, inputs, NULL);
    mmin = mmax = (int)inputs[0];
    nmin = nmax = (int)inputs[1];
    kmin = kmax = (int)inputs[2];
    for (i = 1; i < ntotal; ++i) {
      int m_value, n_value, k_value;
      libxs_predict_get(reference, i, inputs, NULL);
      m_value = (int)inputs[0];
      n_value = (int)inputs[1];
      k_value = (int)inputs[2];
      if (m_value < mmin) mmin = m_value;
      if (mmax < m_value) mmax = m_value;
      if (n_value < nmin) nmin = n_value;
      if (nmax < n_value) nmax = n_value;
      if (k_value < kmin) kmin = k_value;
      if (kmax < k_value) kmax = k_value;
    }
    nm = (size_t)(mmax - mmin + 1);
    nn = (size_t)(nmax - nmin + 1);
    nk = (size_t)(kmax - kmin + 1);
    nelements = nm * nn * nk;
    cube = (float*)malloc(nelements * sizeof(float));
    min_k = (float*)malloc(nm * nn * sizeof(float));
    mean_k = (float*)malloc(nm * nn * sizeof(float));
    ccube = (float*)malloc(nelements * sizeof(float));
    cmin_k = (float*)malloc(nm * nn * sizeof(float));
    cmean_k = (float*)malloc(nm * nn * sizeof(float));
    if (NULL != cube && NULL != min_k && NULL != mean_k
      && NULL != ccube && NULL != cmin_k && NULL != cmean_k)
    {
      tick = libxs_timer_tick();
      for (ni = 0; ni < nn; ++ni) {
        for (mi = 0; mi < nm; ++mi) {
          const size_t index2 = ni * nm + mi;
          float min_value = 1.0f, sum_value = 0.0f, cmin = 1.0f, csum = 0.0f;
          for (ki = 0; ki < nk; ++ki) {
            libxs_predict_info_t info;
            double share, median;
            const size_t index3 = (ki * nn + ni) * nm + mi;
            inputs[0] = (double)(mmin + (int)mi);
            inputs[1] = (double)(nmin + (int)ni);
            inputs[2] = (double)(kmin + (int)ki);
            libxs_predict_eval(NULL, model, inputs, NULL, &info, 1);
            share = deployment_share(&info, gate);
            median = median_confidence(&info);
            cube[index3] = (float)share;
            ccube[index3] = (float)median;
            if (share < min_value) min_value = (float)share;
            if (median < cmin) cmin = (float)median;
            sum_value += (float)share;
            csum += (float)median;
          }
          min_k[index2] = min_value;
          mean_k[index2] = sum_value / (float)nk;
          cmin_k[index2] = cmin;
          cmean_k[index2] = csum / (float)nk;
        }
      }
      ext3[0] = nm;
      ext3[1] = nn;
      ext3[2] = nk;
      ext2[0] = nm;
      ext2[1] = nn;
      result = write_projections(prefix, "", cube, min_k, mean_k, ext3, ext2);
      if (EXIT_SUCCESS == result) {
        result = write_projections(prefix, "_conf", ccube, cmin_k, cmean_k, ext3, ext2);
      }
      if (EXIT_SUCCESS == result) {
        fprintf(stdout, "Confidence maps: M=%d..%d N=%d..%d K=%d..%d"
          " (%lu queries, %.2f s)\n", mmin, mmax, nmin, nmax, kmin, kmax,
          (unsigned long)nelements,
          libxs_timer_duration(tick, libxs_timer_tick()));
      }
    }
  }
  free(cmean_k);
  free(cmin_k);
  free(ccube);
  free(mean_k);
  free(min_k);
  free(cube);
  libxs_predict_destroy(model);
  return result;
}


/**
 * Share of the varying parameters a deployment takes from the prediction at this
 * gate, the rest falling back to their defaults. The lowest confidence over them
 * would say where a whole configuration is predicted, which almost nowhere is.
 */
static double deployment_share(const libxs_predict_info_t* info, double gate)
{
  double result = 0.0;
  int i, ntaken = 0;
  if (NULL != info && NULL != info->confidence && 0 < nconfidence) {
    for (i = 0; i < nconfidence; ++i) {
      const int output = confidence_outputs[i];
      if (output < info->noutputs && info->confidence[output] >= gate) ++ntaken;
    }
    result = (double)ntaken / nconfidence;
  }
  return result;
}


/* The median confidence over the varying parameters, the middle two averaged. */
static double median_confidence(const libxs_predict_info_t* info)
{
  double values[NPARAM], result = 0.0;
  int i, n = 0;
  if (NULL != info && NULL != info->confidence) {
    for (i = 0; i < nconfidence; ++i) {
      const int output = confidence_outputs[i];
      if (output < info->noutputs) {
        const double v = info->confidence[output];
        int k = n++;
        while (0 < k && values[k - 1] > v) {
          values[k] = values[k - 1];
          --k;
        }
        values[k] = v;
      }
    }
    if (0 < n) {
      result = (0 != (n & 1)) ? values[n / 2]
        : (0.5 * (values[n / 2 - 1] + values[n / 2]));
    }
  }
  return result;
}
