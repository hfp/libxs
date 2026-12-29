/******************************************************************************
* Copyright (c) 2009-2026 Hans Pabst                                          *
* Copyright (c) 2009-2026 Intel Corporation                                   *
* This file is part of the LIBXS library.                                     *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/hfp/libxs/                          *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#ifndef LIBXS_TOKEN_H
#define LIBXS_TOKEN_H

#include "libxs_reg.h"

/** Size of a lexical occurrence in bytes, and the longest normalized text. */
#define LIBXS_LEXEME_BYTES 8
#define LIBXS_LEXEME_MAXBYTES 63

#define LIBXS_LEXEME_WORD     0x0001u
#define LIBXS_LEXEME_NUMBER   0x0002u
#define LIBXS_LEXEME_PUNCT    0x0004u
#define LIBXS_LEXEME_MARKUP   0x0008u
#define LIBXS_LEXEME_SENTENCE 0x0010u
#define LIBXS_LEXEME_QUESTION 0x0020u
#define LIBXS_LEXEME_STOP     0x0040u
#define LIBXS_LEXEME_ENTITY   0x0080u
#define LIBXS_LEXEME_BREAK    0x0100u

/**
 * Separator for a multi-token normalization target: `to` may expand one source
 * token into several tokens, e.g. "is not". Only the first emitted token
 * carries the source byte length (and the word-break flag); the continuations
 * carry length zero, so byte accounting over a stream is unchanged by
 * normalization and libxs_lexeme_word_next groups them as one word.
 */
#define LIBXS_LEXNORM_SEPARATOR ' '


/** Vocabulary-backed lexical occurrence used by interpretive consumers. */
LIBXS_EXTERN_C typedef struct libxs_lexeme_t {
  unsigned int id;
  unsigned short length;
  unsigned short flags;
} libxs_lexeme_t;

/** Growable array of lexical occurrences. */
LIBXS_EXTERN_C typedef struct libxs_lexeme_stream_t {
  libxs_lexeme_t* data;
  size_t size;
  size_t capacity;
} libxs_lexeme_stream_t;

/** Decoded properties of one lexical occurrence. */
LIBXS_EXTERN_C typedef struct libxs_lexeme_info_t {
  unsigned int id;
  size_t length;
  unsigned int flags;
  int is_word;
  int is_number;
  int is_punct;
  int has_break;
  int is_sentence;
  int is_question;
  int is_stop;
  int is_entity;
  int is_markup;
} libxs_lexeme_info_t;

/**
 * Lexical rule template IDs. Templates are compiled logic; rules are loadable
 * data that select a template and supply an argument.
 */
enum libxs_lexrule_template_t {
  /** Match a normalized word by libxs_lexrule_wordhash. */
  LIBXS_LRULE_WORD_HASH = 1,
  /** Match a word whose original spelling starts with uppercase. */
  LIBXS_LRULE_WORD_INITIAL_UPPER = 2,
  /** Match a punctuation token by character. */
  LIBXS_LRULE_PUNCT_CHAR = 3
};

/** Lexical rule actions. */
enum libxs_lexrule_action_t {
  LIBXS_LRULE_SET = 1,
  LIBXS_LRULE_CLEAR = 2
};

/**
 * Fixed-size lexical classification rule: storable in a registry. tmpl selects
 * the match pattern, argument parameterizes it, and action sets or clears flags.
 */
LIBXS_EXTERN_C typedef struct libxs_lexrule_t {
  unsigned char tmpl;
  unsigned char action;
  unsigned short flags;
  unsigned int argument;
  unsigned char pad[8];
} libxs_lexrule_t;

/** Context passed to lexical rule evaluation. */
LIBXS_EXTERN_C typedef struct libxs_lexrule_ctx_t {
  const unsigned char* text;
  int length;
  unsigned int flags;
  unsigned int hash;
} libxs_lexrule_ctx_t;

/** Opaque lexical vocabulary. Token id 0 is reserved for unknown. */
LIBXS_EXTERN_C typedef struct libxs_lexicon_t libxs_lexicon_t;

/** Data-only lexical normalization: map normalized `from` text to `to`. */
LIBXS_EXTERN_C typedef struct libxs_lexnorm_t {
  char from[LIBXS_LEXEME_MAXBYTES + 1];
  char to[LIBXS_LEXEME_MAXBYTES + 1];
} libxs_lexnorm_t;


/** Decode all lexical occurrence properties into an info struct. */
LIBXS_API void libxs_lexeme_info(const libxs_lexeme_t* lexeme,
  libxs_lexeme_info_t* info);

/** Number of lexical pieces in the source word beginning at pos. */
LIBXS_API size_t libxs_lexeme_word_next(const libxs_lexeme_t* lexemes,
  size_t nlexemes, size_t pos);

/** Create a lexical vocabulary. */
LIBXS_API libxs_lexicon_t* libxs_lexicon_create(void);

/** Destroy a lexical vocabulary (NULL is accepted). */
LIBXS_API void libxs_lexicon_destroy(libxs_lexicon_t* lexicon);

/** Number of vocabulary entries, excluding reserved id 0. */
LIBXS_API unsigned int libxs_lexicon_size(const libxs_lexicon_t* lexicon);

/** Map normalized token text to an id; create non-zero interns missing text. */
LIBXS_API unsigned int libxs_lexicon_id(libxs_lexicon_t* lexicon,
  const char* text, int length, unsigned int flags, int create);

/** Save lexical vocabulary to a binary buffer. */
LIBXS_API int libxs_lexicon_save(const libxs_lexicon_t* lexicon,
  void* buffer, size_t* size);

/**
 * Load a lexical vocabulary saved with libxs_lexicon_save, or NULL. A
 * vocabulary written by a different version of the library is rejected rather
 * than misread, so NULL does not mean the buffer held nothing: a caller that
 * falls back to an empty vocabulary renumbers the ids that a corpus or a model
 * saved beside it still refers to.
 */
LIBXS_API libxs_lexicon_t* libxs_lexicon_load(const void* buffer, size_t size);

/** Query normalized token text and class flags by vocabulary id. */
LIBXS_API const char* libxs_lexicon_text(const libxs_lexicon_t* lexicon,
  unsigned int id, int* length, unsigned int* flags);

/**
 * How often the vocabulary interned the text of an id, i.e. its occurrence
 * count over everything encoded into it (0 if the id is unknown). Only the
 * interning path counts, so a lookup does not inflate a frequency.
 */
LIBXS_API unsigned int libxs_lexicon_count(const libxs_lexicon_t* lexicon,
  unsigned int id);

/** Initialize an empty lexical token stream. */
LIBXS_API void libxs_lexeme_stream_init(libxs_lexeme_stream_t* stream);

/** Ensure the stream can hold at least capacity lexical tokens. */
LIBXS_API int libxs_lexeme_stream_reserve(libxs_lexeme_stream_t* stream,
  size_t capacity);

/** Append a lexical token to the stream. */
LIBXS_API int libxs_lexeme_stream_push(libxs_lexeme_stream_t* stream,
  const libxs_lexeme_t* lexeme);

/** Release all memory held by a lexical token stream. */
LIBXS_API void libxs_lexeme_stream_release(libxs_lexeme_stream_t* stream);

/**
 * Whether the character at text[0] belongs to a word, and how many bytes it spans
 * (via length, which may be NULL). Handles multi-byte encodings: an encoded letter
 * such as an umlaut is a word character while encoded punctuation such as a
 * typographic apostrophe is not, so "don<U+2019>t" stays three lexemes while a
 * German word stays one. Callers that scan word spans themselves should use this
 * rather than ctype, which rejects every byte of an encoded letter.
 */
LIBXS_API int libxs_lexeme_is_word_char(const unsigned char* text, size_t size,
  int* length);

/**
 * Encode text into stable lexical token ids. Words are lowercased and then can
 * be rewritten by caller-supplied normalization rules. Numbers are mapped to
 * <num>, punctuation is preserved, and class flags are assigned by built-in
 * detection followed by optional lexical rules.
 */
LIBXS_API int libxs_lexeme_stream_encode(libxs_lexicon_t* lexicon,
  libxs_lexeme_stream_t* stream, const unsigned char* text, size_t size,
  const libxs_lexrule_t* rules, int nrules,
  const libxs_lexnorm_t* norms, int nnorms, int create);

/** Hash of a normalized word: the argument of a LIBXS_LRULE_WORD_HASH rule. */
LIBXS_API unsigned int libxs_lexrule_wordhash(
  const unsigned char* word, int len);

/** Evaluate lexical classification rules and return the resulting flags. */
LIBXS_API unsigned int libxs_lexrule_eval(const libxs_lexrule_ctx_t* ctx,
  const libxs_lexrule_t* rules, int nrules);

/** Load lexical rules from registry (key prefix "LRULE:"). */
LIBXS_API int libxs_lexrule_load(const libxs_registry_t* registry,
  libxs_lexrule_t* rules, int max_rules);

/** Save lexical rules to registry (key prefix "LRULE:"). */
LIBXS_API int libxs_lexrule_save(libxs_registry_t* registry,
  const libxs_lexrule_t* rules, int nrules);

/** Populate rules[] with built-in lexical defaults. */
LIBXS_API int libxs_lexrule_defaults(libxs_lexrule_t* rules, int max_rules);

LIBXS_API_INLINE size_t libxs_lexeme_len(const libxs_lexeme_t* lexeme)
{
  return (NULL != lexeme) ? (size_t)lexeme->length : 0;
}

LIBXS_API_INLINE int libxs_lexeme_has_break(const libxs_lexeme_t* lexeme)
{
  return (NULL != lexeme && 0 != (lexeme->flags & LIBXS_LEXEME_BREAK))
    ? 1 : 0;
}

LIBXS_API_INLINE int libxs_lexeme_is_sentence_end(
  const libxs_lexeme_t* lexeme)
{
  return (NULL != lexeme && 0 != (lexeme->flags & LIBXS_LEXEME_SENTENCE))
    ? 1 : 0;
}

/* header-only: include implementation */
#if defined(LIBXS_SOURCE) && !defined(LIBXS_SOURCE_H)
# include "libxs_source.h"
#endif

#endif /*LIBXS_TOKEN_H*/
