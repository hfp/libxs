/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxs/libxs_token.h>

/* below this share of a question's term weight the best unit is no answer */
#define RETRIEVAL_CONFIDENCE 0.5
#define RETRIEVAL_BM25_K 1.2
#define RETRIEVAL_BM25_B 0.75
/* a unit that declares the term asked for outweighs the units that mention it */
#define RETRIEVAL_BONUS 2.0
/* a word the files do not have says more against an answer than a rare one for it */
#define RETRIEVAL_UNKNOWN 2.0
#define RETRIEVAL_LEVELS 6
#define RETRIEVAL_TERMS 64
#define RETRIEVAL_HITS 32
#define RETRIEVAL_RULES 256
#define RETRIEVAL_LINE 4096
#define RETRIEVAL_ISBLANK(C) (' ' == (C) || '\t' == (C) || '\r' == (C))
#define RETRIEVAL_ISIDENT(C) (('a' <= (C) && (C) <= 'z') || ('A' <= (C) && (C) <= 'Z') \
  || ('0' <= (C) && (C) <= '9') || '_' == (C))

typedef enum line_kind_t {
  LINE_BLANK, LINE_TEXT, LINE_FENCE, LINE_HEADING, LINE_ROW
} line_kind_t;

typedef struct term_t {
  unsigned int id;
  unsigned short count, declared;
} term_t;

typedef struct heading_t {
  const char* text;
  int size, parent;
} heading_t;

/* a paragraph, a table row, or a code block with the paragraph that follows it */
typedef struct unit_t {
  const char* text;
  size_t size, first;
  int file, line, heading, nterms, nwords;
} unit_t;

typedef struct corpus_t {
  libxs_lexicon_t* lexicon;
  libxs_lexeme_stream_t stream;
  libxs_lexrule_t rules[RETRIEVAL_RULES];
  char** paths;
  char** texts;
  size_t* sizes;
  heading_t* headings;
  unit_t* units;
  term_t* terms;
  unsigned int* ids;
  unsigned int* df;
  size_t nheadings, cheadings, nunits, cunits, nterms, cterms, cids, ndf;
  double nwords;
  int nrules;
} corpus_t;

typedef struct query_t {
  unsigned int id[RETRIEVAL_TERMS];
  double weight[RETRIEVAL_TERMS];
  double total;
  int nterms, nunknown;
} query_t;

typedef struct hit_t {
  size_t unit;
  double score, confidence;
} hit_t;

static void usage(const char* program);
static void* grow(void* data, size_t* capacity, size_t size, size_t elemsize);
static int compare_ids(const void* a, const void* b);
static const char* find_text(const char* text, size_t size, const char* what);
static const char* base_name(const char* path);
static int read_file(const char* path, char** text, size_t* size);
static line_kind_t line_kind(const char* line, size_t size);
static term_t* find_term(term_t* terms, int nterms, unsigned int id);
static double term_weight(const corpus_t* corpus, unsigned int id);
static int corpus_words(corpus_t* corpus, const char* text, size_t size, size_t* nids);
static void corpus_declare(corpus_t* corpus, unit_t* unit, const char* name, size_t size);
static void corpus_code(corpus_t* corpus, unit_t* unit, size_t code);
static void corpus_row(corpus_t* corpus, unit_t* unit);
static int corpus_unit(corpus_t* corpus, int file, int heading, const char* text,
  size_t size, int line, size_t code, int row);
static int corpus_flush(corpus_t* corpus, int file, int heading, const char* text,
  const size_t span[4], int line[2], int all);
static int corpus_file(corpus_t* corpus, int file);
static int corpus_finish(corpus_t* corpus);
static void corpus_release(corpus_t* corpus);
static void query_text(corpus_t* corpus, const char* text, query_t* query);
static int query_rank(const corpus_t* corpus, const query_t* query, hit_t hits[],
  int maxhits);
static void print_terms(const corpus_t* corpus, const query_t* query);
static void print_citation(const corpus_t* corpus, const hit_t* hit);
static void answer(corpus_t* corpus, const char* question, double confidence,
  int nlist, int terms);
static int check_fixture(corpus_t* corpus, const char* path, double confidence);


int main(int argc, char* argv[])
{
  corpus_t corpus;
  double confidence = RETRIEVAL_CONFIDENCE;
  const char* fixture = NULL;
  int nlist = 1, terms = 0, nfiles = 0, help = 0, i = 1;
  int result = EXIT_SUCCESS;
  memset(&corpus, 0, sizeof(corpus));
  libxs_init();

  for (; i < argc && '-' == argv[i][0] && EXIT_SUCCESS == result; ++i) {
    const char *const value = (i + 1 < argc) ? argv[i + 1] : NULL;
    switch (argv[i][1]) {
      case 'k': if (NULL != value) nlist = atoi(value); break;
      case 'c': if (NULL != value) confidence = strtod(value, NULL); break;
      case 'e': fixture = value; break;
      case 't': terms = 1; break;
      case 'h': help = 1; break;
      default: result = EXIT_FAILURE;
    }
    if (NULL != strchr("kce", argv[i][1]) && '\0' != argv[i][1]) {
      if (NULL != value) ++i; else result = EXIT_FAILURE;
    }
  }
  if (EXIT_SUCCESS != result || 0 != help || argc <= i || 1 > nlist) {
    usage(argv[0]);
    if (0 == help) result = EXIT_FAILURE;
  }
  else {
    nfiles = argc - i;
    corpus.lexicon = libxs_lexicon_create();
    corpus.nrules = libxs_lexrule_defaults(corpus.rules, RETRIEVAL_RULES);
    corpus.paths = argv + i;
    corpus.texts = (char**)calloc((size_t)nfiles, sizeof(char*));
    corpus.sizes = (size_t*)calloc((size_t)nfiles, sizeof(size_t));
    libxs_lexeme_stream_init(&corpus.stream);
    if (NULL == corpus.lexicon || NULL == corpus.texts || NULL == corpus.sizes) {
      result = EXIT_FAILURE;
    }
    for (i = 0; i < nfiles && EXIT_SUCCESS == result; ++i) {
      result = read_file(corpus.paths[i], corpus.texts + i, corpus.sizes + i);
      if (EXIT_SUCCESS == result) result = corpus_file(&corpus, i);
      else fprintf(stderr, "ERROR: cannot read %s\n", corpus.paths[i]);
    }
    if (EXIT_SUCCESS == result) result = corpus_finish(&corpus);
    if (EXIT_SUCCESS == result && NULL != fixture) {
      result = check_fixture(&corpus, fixture, confidence);
    }
    if (EXIT_SUCCESS == result && NULL == fixture) {
      char line[RETRIEVAL_LINE];
      while (NULL != fgets(line, sizeof(line), stdin)) {
        line[strcspn(line, "\r\n")] = '\0';
        if ('\0' != line[0]) answer(&corpus, line, confidence, nlist, terms);
      }
    }
    for (i = 0; i < nfiles; ++i) if (NULL != corpus.texts) free(corpus.texts[i]);
    corpus_release(&corpus);
  }

  libxs_finalize();
  return result;
}


static void usage(const char* program)
{
  fprintf(stderr, "Usage: %s [options] file.md... <questions\n"
    "  -k N     list the N best passages instead of one answer (at most %i)\n"
    "  -c X     confidence below which no answer is given (default %.1f)\n"
    "  -e FILE  check the questions of FILE: kind|question|file|text\n"
    "  -t       print the terms of each question\n"
    "  -h       print this help\n", program, RETRIEVAL_HITS, RETRIEVAL_CONFIDENCE);
}


static void* grow(void* data, size_t* capacity, size_t size, size_t elemsize)
{
  void* result = data;
  if (*capacity < size) {
    const size_t next = 2 * size + 64;
    result = realloc(data, next * elemsize);
    if (NULL != result) *capacity = next;
  }
  return result;
}


static int compare_ids(const void* a, const void* b)
{
  const unsigned int ia = *(const unsigned int*)a, ib = *(const unsigned int*)b;
  return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
}


static const char* find_text(const char* text, size_t size, const char* what)
{
  const size_t length = strlen(what);
  const char* result = NULL;
  size_t i = 0;
  for (; NULL == result && i + length <= size; ++i) {
    if (0 == memcmp(text + i, what, length)) result = text + i;
  }
  return result;
}


static const char* base_name(const char* path)
{
  const char* result = path;
  for (; '\0' != *path; ++path) if ('/' == *path || '\\' == *path) result = path + 1;
  return result;
}


static int read_file(const char* path, char** text, size_t* size)
{
  FILE *const file = fopen(path, "rb");
  int result = EXIT_FAILURE;
  if (NULL != file) {
    long length = -1;
    if (0 == fseek(file, 0, SEEK_END)) length = ftell(file);
    if (0 <= length && 0 == fseek(file, 0, SEEK_SET)) {
      char *const buffer = (char*)malloc((size_t)length + 1);
      if (NULL != buffer && (size_t)length == fread(buffer, 1, (size_t)length, file)) {
        buffer[length] = '\0';
        *text = buffer;
        *size = (size_t)length;
        result = EXIT_SUCCESS;
      }
      else free(buffer);
    }
    fclose(file);
  }
  return result;
}


static line_kind_t line_kind(const char* line, size_t size)
{
  line_kind_t result = LINE_TEXT;
  size_t level = 0;
  while (level < size && '#' == line[level]) ++level;
  if (0 == size) result = LINE_BLANK;
  else if (3 <= size && 0 == memcmp(line, "```", 3)) result = LINE_FENCE;
  else if ('|' == line[0]) result = LINE_ROW;
  else if (0 < level && level <= RETRIEVAL_LEVELS && level < size && ' ' == line[level]) {
    result = LINE_HEADING;
  }
  return result;
}


static term_t* find_term(term_t* terms, int nterms, unsigned int id)
{
  term_t* result = NULL;
  int lo = 0, hi = nterms - 1;
  while (lo <= hi && NULL == result) {
    const int mid = lo + (hi - lo) / 2;
    if (terms[mid].id == id) result = terms + mid;
    else if (terms[mid].id < id) lo = mid + 1;
    else hi = mid - 1;
  }
  return result;
}


static double term_weight(const corpus_t* corpus, unsigned int id)
{
  const double n = (double)corpus->nunits;
  const double df = (id < corpus->ndf) ? (double)corpus->df[id] : 0.0;
  return log(1.0 + (n - df + 0.5) / (df + 0.5));
}


/* append the ids of the words of a text, stop words and single letters excluded */
static int corpus_words(corpus_t* corpus, const char* text, size_t size, size_t* nids)
{
  int result;
  size_t i = 0;
  corpus->stream.size = 0;
  result = libxs_lexeme_stream_encode(corpus->lexicon, &corpus->stream,
    (const unsigned char*)text, size, corpus->rules, corpus->nrules, NULL, 0, 1);
  for (; i < corpus->stream.size && EXIT_SUCCESS == result; ++i) {
    const libxs_lexeme_t *const lexeme = corpus->stream.data + i;
    if (0 != (LIBXS_LEXEME_WORD & lexeme->flags) && 0 == (LIBXS_LEXEME_STOP & lexeme->flags)
      && 1 < lexeme->length && 0 != lexeme->id)
    {
      unsigned int *const ids = (unsigned int*)grow(corpus->ids, &corpus->cids, *nids + 1,
        sizeof(unsigned int));
      if (NULL != ids) {
        corpus->ids = ids;
        ids[*nids] = lexeme->id;
        ++*nids;
      }
      else result = EXIT_FAILURE;
    }
  }
  return result;
}


static void corpus_declare(corpus_t* corpus, unit_t* unit, const char* name, size_t size)
{
  char buffer[LIBXS_LEXEME_MAXBYTES + 1];
  if (0 < size && size <= LIBXS_LEXEME_MAXBYTES) {
    term_t* term;
    size_t i = 0;
    for (; i < size; ++i) {
      buffer[i] = (char)(('A' <= name[i] && name[i] <= 'Z') ? (name[i] - 'A' + 'a') : name[i]);
    }
    term = find_term(corpus->terms + unit->first, unit->nterms,
      libxs_lexicon_id(corpus->lexicon, buffer, (int)size, 0, 0));
    if (NULL != term) term->declared = 1;
  }
}


/**
 * A prototype starts in the first column with its type, which is what tells it
 * from a call in an example: a call is indented, assigned, or starts the line.
 */
static void corpus_code(corpus_t* corpus, unit_t* unit, size_t code)
{
  const char *const text = unit->text;
  size_t begin = 0, i = 0;
  for (; i <= code; ++i) {
    if (i == code || '\n' == text[i]) {
      const char *const line = text + begin;
      const size_t size = i - begin;
      size_t b = 0, e = 0;
      if (7 < size && 0 == memcmp(line, "#define", 7)) {
        b = 7;
        while (b < size && RETRIEVAL_ISBLANK(line[b])) ++b;
        e = b;
        while (e < size && RETRIEVAL_ISIDENT(line[e])) ++e;
        corpus_declare(corpus, unit, line + b, e - b);
      }
      else if (0 < size && RETRIEVAL_ISIDENT(line[0])) {
        while (e < size && '(' != line[e] && '=' != line[e]) ++e;
        if (e < size && '(' == line[e] && (e + 1 == size || '*' != line[e + 1])) {
          while (0 < e && RETRIEVAL_ISBLANK(line[e - 1])) --e;
          b = e;
          while (0 < b && RETRIEVAL_ISIDENT(line[b - 1])) --b;
          if (0 < b) corpus_declare(corpus, unit, line + b, e - b);
        }
      }
      begin = i + 1;
    }
  }
}


/* the first cell of a table row names what the row documents, if it is an identifier */
static void corpus_row(corpus_t* corpus, unit_t* unit)
{
  const char *const text = unit->text;
  size_t b = 1, e, i;
  int underscore = 0;
  while (b < unit->size && (RETRIEVAL_ISBLANK(text[b]) || '`' == text[b])) ++b;
  e = b;
  while (e < unit->size && RETRIEVAL_ISIDENT(text[e])) {
    if ('_' == text[e]) underscore = 1;
    ++e;
  }
  i = e;
  if (i < unit->size && '(' == text[i]) {
    while (i < unit->size && ')' != text[i] && '|' != text[i]) ++i;
    if (i < unit->size && ')' == text[i]) ++i;
  }
  while (i < unit->size && (RETRIEVAL_ISBLANK(text[i]) || '`' == text[i])) ++i;
  if (0 != underscore && i < unit->size && '|' == text[i]) {
    corpus_declare(corpus, unit, text + b, e - b);
  }
}


static int corpus_unit(corpus_t* corpus, int file, int heading, const char* text,
  size_t size, int line, size_t code, int row)
{
  unit_t *const units = (unit_t*)grow(corpus->units, &corpus->cunits, corpus->nunits + 1,
    sizeof(unit_t));
  int result = (NULL != units) ? EXIT_SUCCESS : EXIT_FAILURE;
  size_t nids = 0, i = 0;
  int h = heading;
  if (EXIT_SUCCESS == result) {
    corpus->units = units;
    result = corpus_words(corpus, text, size, &nids);
  }
  /* the headings above a unit say what it is about, and seldom does its own text */
  for (; 0 <= h && EXIT_SUCCESS == result; h = corpus->headings[h].parent) {
    result = corpus_words(corpus, corpus->headings[h].text, (size_t)corpus->headings[h].size,
      &nids);
  }
  if (EXIT_SUCCESS == result && 0 < nids) {
    term_t *const terms = (term_t*)grow(corpus->terms, &corpus->cterms,
      corpus->nterms + nids, sizeof(term_t));
    if (NULL != terms) {
      unit_t *const unit = corpus->units + corpus->nunits;
      corpus->terms = terms;
      qsort(corpus->ids, nids, sizeof(unsigned int), compare_ids);
      unit->text = text;
      unit->size = size;
      unit->first = corpus->nterms;
      unit->file = file;
      unit->line = line;
      unit->heading = heading;
      unit->nwords = (int)nids;
      unit->nterms = 0;
      for (; i < nids; ++i) {
        term_t *const term = terms + unit->first + unit->nterms;
        if (0 < i && corpus->ids[i - 1] == corpus->ids[i]) {
          if (USHRT_MAX > term[-1].count) ++term[-1].count;
        }
        else {
          term->id = corpus->ids[i];
          term->count = 1;
          term->declared = 0;
          ++unit->nterms;
        }
      }
      if (0 < code) corpus_code(corpus, unit, code);
      if (0 != row) corpus_row(corpus, unit);
      corpus->nterms += (size_t)unit->nterms;
      corpus->nwords += (double)nids;
      ++corpus->nunits;
    }
    else result = EXIT_FAILURE;
  }
  return result;
}


/* span holds a code block and a paragraph (begin and end each), line their first lines */
static int corpus_flush(corpus_t* corpus, int file, int heading, const char* text,
  const size_t span[4], int line[2], int all)
{
  int result = EXIT_SUCCESS;
  if (0 != line[1]) {
    if (0 != line[0]) {
      result = corpus_unit(corpus, file, heading, text + span[0], span[3] - span[0],
        line[0], span[1] - span[0], 0);
    }
    else {
      result = corpus_unit(corpus, file, heading, text + span[2], span[3] - span[2],
        line[1], 0, 0);
    }
    line[0] = line[1] = 0;
  }
  else if (0 != line[0] && 0 != all) {
    result = corpus_unit(corpus, file, heading, text + span[0], span[1] - span[0],
      line[0], span[1] - span[0], 0);
    line[0] = 0;
  }
  return result;
}


static int corpus_file(corpus_t* corpus, int file)
{
  const char *const text = corpus->texts[file];
  const size_t size = corpus->sizes[file];
  size_t span[4] = { 0, 0, 0, 0 }, begin = 0, i = 0;
  int level[RETRIEVAL_LEVELS + 1], line[2] = { 0, 0 };
  int heading = -1, fence = 0, number = 1, k;
  int result = EXIT_SUCCESS;
  for (k = 0; k <= RETRIEVAL_LEVELS; ++k) level[k] = -1;
  for (; i <= size && EXIT_SUCCESS == result; ++i) {
    if (i == size || '\n' == text[i]) {
      size_t first = begin, last = i;
      line_kind_t kind;
      while (first < i && RETRIEVAL_ISBLANK(text[first])) ++first;
      while (first < last && RETRIEVAL_ISBLANK(text[last - 1])) --last;
      kind = line_kind(text + first, last - first);
      if (0 != fence) {
        if (LINE_FENCE == kind || i == size) {
          span[1] = i;
          fence = 0;
        }
      }
      else {
        if (LINE_TEXT != kind) {
          result = corpus_flush(corpus, file, heading, text, span, line,
            (LINE_BLANK != kind) ? 1 : 0);
        }
        if (LINE_TEXT == kind) {
          if (0 == line[1]) {
            span[2] = begin;
            line[1] = number;
          }
          span[3] = i;
        }
        else if (LINE_FENCE == kind) {
          span[0] = begin;
          line[0] = number;
          fence = 1;
        }
        else if (LINE_ROW == kind && EXIT_SUCCESS == result) {
          if (strspn(text + first, "|-: \t") < last - first) {
            result = corpus_unit(corpus, file, heading, text + first, last - first,
              number, 0, 1);
          }
        }
        else if (LINE_HEADING == kind && EXIT_SUCCESS == result) {
          heading_t *const headings = (heading_t*)grow(corpus->headings, &corpus->cheadings,
            corpus->nheadings + 1, sizeof(heading_t));
          size_t depth = 0;
          while ('#' == text[first + depth]) ++depth;
          if (NULL != headings) {
            heading_t *const entry = headings + corpus->nheadings;
            corpus->headings = headings;
            entry->text = text + first + depth + 1;
            entry->size = (int)(last - first - depth - 1);
            entry->parent = -1;
            for (k = 1; k < (int)depth; ++k) if (0 <= level[k]) entry->parent = level[k];
            heading = level[depth] = (int)corpus->nheadings;
            for (k = (int)depth + 1; k <= RETRIEVAL_LEVELS; ++k) level[k] = -1;
            ++corpus->nheadings;
          }
          else result = EXIT_FAILURE;
        }
      }
      begin = i + 1;
      ++number;
    }
  }
  if (EXIT_SUCCESS == result) {
    result = corpus_flush(corpus, file, heading, text, span, line, 1);
  }
  return result;
}


static int corpus_finish(corpus_t* corpus)
{
  int result = EXIT_FAILURE;
  size_t i = 0;
  corpus->ndf = (size_t)libxs_lexicon_size(corpus->lexicon) + 1;
  corpus->df = (unsigned int*)calloc(corpus->ndf, sizeof(unsigned int));
  if (NULL != corpus->df && 0 < corpus->nunits) {
    for (; i < corpus->nterms; ++i) {
      if (corpus->terms[i].id < corpus->ndf) ++corpus->df[corpus->terms[i].id];
    }
    result = EXIT_SUCCESS;
  }
  else fprintf(stderr, "ERROR: nothing to answer from\n");
  return result;
}


static void corpus_release(corpus_t* corpus)
{
  libxs_lexeme_stream_release(&corpus->stream);
  libxs_lexicon_destroy(corpus->lexicon);
  free(corpus->texts);
  free(corpus->sizes);
  free(corpus->headings);
  free(corpus->units);
  free(corpus->terms);
  free(corpus->ids);
  free(corpus->df);
}


static void query_text(corpus_t* corpus, const char* text, query_t* query)
{
  size_t i = 0;
  int k;
  memset(query, 0, sizeof(*query));
  corpus->stream.size = 0;
  libxs_lexeme_stream_encode(corpus->lexicon, &corpus->stream, (const unsigned char*)text,
    strlen(text), corpus->rules, corpus->nrules, NULL, 0, 0);
  for (; i < corpus->stream.size; ++i) {
    const libxs_lexeme_t *const lexeme = corpus->stream.data + i;
    if (0 != (LIBXS_LEXEME_WORD & lexeme->flags) && 0 == (LIBXS_LEXEME_STOP & lexeme->flags)
      && 1 < lexeme->length)
    {
      for (k = 0; k < query->nterms && query->id[k] != lexeme->id; ++k) {}
      if (0 == lexeme->id) ++query->nunknown;
      else if (k == query->nterms && RETRIEVAL_TERMS > k) {
        query->id[k] = lexeme->id;
        query->weight[k] = term_weight(corpus, lexeme->id);
        query->total += query->weight[k];
        ++query->nterms;
      }
    }
  }
  query->total += RETRIEVAL_UNKNOWN * query->nunknown * term_weight(corpus, 0);
}


static int query_rank(const corpus_t* corpus, const query_t* query, hit_t hits[],
  int maxhits)
{
  const double average = corpus->nwords / (double)corpus->nunits;
  int result = 0, k;
  size_t i = 0;
  for (; i < corpus->nunits && 0.0 < query->total; ++i) {
    const unit_t *const unit = corpus->units + i;
    const double norm = RETRIEVAL_BM25_K * (1.0 - RETRIEVAL_BM25_B
      + RETRIEVAL_BM25_B * unit->nwords / average);
    double score = 0.0, cover = 0.0;
    for (k = 0; k < query->nterms; ++k) {
      const term_t *const term = find_term(corpus->terms + unit->first, unit->nterms,
        query->id[k]);
      if (NULL != term) {
        score += query->weight[k] * term->count * (RETRIEVAL_BM25_K + 1.0)
          / (term->count + norm);
        if (0 != term->declared) score += RETRIEVAL_BONUS * query->weight[k];
        cover += query->weight[k];
      }
    }
    if (0.0 < score && (result < maxhits || hits[result - 1].score < score)) {
      int pos = (result < maxhits) ? result : (maxhits - 1);
      for (; 0 < pos && hits[pos - 1].score < score; --pos) hits[pos] = hits[pos - 1];
      hits[pos].unit = i;
      hits[pos].score = score;
      hits[pos].confidence = cover / query->total;
      if (result < maxhits) ++result;
    }
  }
  return result;
}


static void print_terms(const corpus_t* corpus, const query_t* query)
{
  int k = 0;
  for (; k < query->nterms; ++k) {
    int length = 0;
    const char *const text = libxs_lexicon_text(corpus->lexicon, query->id[k], &length, NULL);
    printf("term: %.*s, in %u of %lu passages, weight %.2f\n", length,
      (NULL != text) ? text : "", corpus->df[query->id[k]],
      (unsigned long)corpus->nunits, query->weight[k]);
  }
  if (0 < query->nunknown) {
    printf("term: %i not in the files, weight %.2f each\n", query->nunknown,
      RETRIEVAL_UNKNOWN * term_weight(corpus, 0));
  }
}


static void print_citation(const corpus_t* corpus, const hit_t* hit)
{
  const unit_t *const unit = corpus->units + hit->unit;
  if (0 <= unit->heading) {
    printf("%.*s (%s:%i), confidence %.2f\n", corpus->headings[unit->heading].size,
      corpus->headings[unit->heading].text, corpus->paths[unit->file], unit->line,
      hit->confidence);
  }
  else {
    printf("%s:%i, confidence %.2f\n", corpus->paths[unit->file], unit->line,
      hit->confidence);
  }
}


static void answer(corpus_t* corpus, const char* question, double confidence,
  int nlist, int terms)
{
  hit_t hits[RETRIEVAL_HITS];
  query_t query;
  int nhits, k = 0;
  query_text(corpus, question, &query);
  nhits = query_rank(corpus, &query, hits, (RETRIEVAL_HITS < nlist) ? RETRIEVAL_HITS : nlist);
  if (0 != terms) print_terms(corpus, &query);
  if (1 < nlist) {
    for (; k < nhits; ++k) print_citation(corpus, hits + k);
  }
  else if (0 < nhits && confidence <= hits[0].confidence) {
    const unit_t *const unit = corpus->units + hits[0].unit;
    printf("%.*s\ncitation: ", (int)unit->size, unit->text);
    print_citation(corpus, hits);
  }
  else {
    printf("No answer in the given files (confidence %.2f).\n",
      (0 < nhits) ? hits[0].confidence : 0.0);
  }
}


/**
 * A line is kind|question|file|text: I for an identifier in the question, P for
 * a paraphrase, N for a question the files must not answer. A lowercase kind is
 * a known miss, which is reported and does not fail the check.
 */
static int check_fixture(corpus_t* corpus, const char* path, double confidence)
{
  static const char kinds[] = "IPN";
  FILE *const file = fopen(path, "r");
  int tally[3][3], number = 0, k;
  int result = (NULL != file) ? EXIT_SUCCESS : EXIT_FAILURE;
  char line[RETRIEVAL_LINE];
  memset(tally, 0, sizeof(tally));
  if (NULL == file) fprintf(stderr, "ERROR: cannot read %s\n", path);
  while (NULL != file && NULL != fgets(line, sizeof(line), file)) {
    char* field[4] = { NULL, NULL, NULL, NULL };
    ++number;
    line[strcspn(line, "\r\n")] = '\0';
    field[0] = line;
    for (k = 1; k < 4 && NULL != field[k - 1]; ++k) {
      field[k] = strchr(field[k - 1], '|');
      if (NULL != field[k]) *field[k]++ = '\0';
    }
    if ('\0' != line[0] && '#' != line[0]) {
      const char known = (char)(('a' <= line[0] && line[0] <= 'z') ? 1 : 0);
      const char upper = (char)((0 != known) ? (line[0] - 'a' + 'A') : line[0]);
      const char *const kind = ('\0' != upper) ? strchr(kinds, upper) : NULL;
      if (NULL != kind && '\0' == line[1] && NULL != field[3]) {
        hit_t hit;
        query_t query;
        int outcome = 2, pass;
        query_text(corpus, field[1], &query);
        if (0 < query_rank(corpus, &query, &hit, 1) && confidence <= hit.confidence) {
          const unit_t *const unit = corpus->units + hit.unit;
          outcome = ('N' != upper && 0 == strcmp(field[2], base_name(corpus->paths[unit->file]))
            && NULL != find_text(unit->text, unit->size, field[3])) ? 0 : 1;
        }
        pass = ('N' == upper) ? (2 == outcome) : (0 == outcome);
        ++tally[kind - kinds][outcome];
        if (0 == pass && 0 == known) {
          fprintf(stderr, "%s:%i: %s: %s\n", path, number,
            (2 == outcome) ? "no answer" : "wrong answer", field[1]);
          result = EXIT_FAILURE;
        }
        else if (0 != pass && 0 != known) {
          fprintf(stderr, "%s:%i: passes, yet marked as a known miss\n", path, number);
        }
      }
      else {
        fprintf(stderr, "%s:%i: not kind|question|file|text\n", path, number);
        result = EXIT_FAILURE;
      }
    }
  }
  if (NULL != file) {
    printf("I: %i right, %i wrong, %i without answer\n", tally[0][0], tally[0][1], tally[0][2]);
    printf("P: %i right, %i wrong, %i without answer\n", tally[1][0], tally[1][1], tally[1][2]);
    printf("N: %i without answer, %i answered\n", tally[2][2], tally[2][1]);
    fclose(file);
  }
  return result;
}
