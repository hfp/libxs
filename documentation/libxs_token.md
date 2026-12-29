# Lexical Tokens

Header: `libxs_token.h`

Vocabulary-backed lexemes for interpretation, matching, and rules: text is
split into words, numbers, and punctuation, each of which maps to a stable id
of a persistent lexicon and carries class flags.

## Lexical API

`libxs_lexeme_t` is an 8-byte (`LIBXS_LEXEME_BYTES`) lexical occurrence:

```C
typedef struct libxs_lexeme_t {
  unsigned int id;
  unsigned short length;
  unsigned short flags;
} libxs_lexeme_t;
```

`libxs_lexeme_stream_encode` normalizes words, maps them through a persistent
lexicon, applies caller-owned normalization and classification rules, and
emits stable IDs. The result is not reversible: spelling, case, and whitespace
are not kept.

```C
int libxs_lexeme_stream_encode(libxs_lexicon_t* lexicon,
  libxs_lexeme_stream_t* stream, const unsigned char* text, size_t size,
  const libxs_lexrule_t* rules, int nrules,
  const libxs_lexnorm_t* norms, int nnorms, int create);
```

Words are lowercased, then rewritten by `norms` (may be NULL), numbers become
`<num>`, and punctuation is kept. Class flags come from built-in detection and
then `rules` (may be NULL). A non-zero `create` interns unknown words into the
lexicon; otherwise they receive id 0. The lexemes are appended to `stream`.
Returns `EXIT_SUCCESS` or `EXIT_FAILURE`.

```C
typedef struct libxs_lexnorm_t {
  char from[LIBXS_LEXEME_MAXBYTES + 1];
  char to[LIBXS_LEXEME_MAXBYTES + 1];
} libxs_lexnorm_t;
```

Maps normalized `from` text to `to`. `to` may hold several words separated by
`LIBXS_LEXNORM_SEPARATOR` (space), e.g., "is not": only the first emitted
lexeme carries the source length, the others carry length zero. Normalized text
is at most `LIBXS_LEXEME_MAXBYTES` (63) bytes.

Lexeme flags (`libxs_lexeme_t::flags`):

| Flag | Meaning |
|:-----|:--------|
| `LIBXS_LEXEME_WORD` | Word |
| `LIBXS_LEXEME_NUMBER` | Number |
| `LIBXS_LEXEME_PUNCT` | Punctuation |
| `LIBXS_LEXEME_MARKUP` | Markup |
| `LIBXS_LEXEME_SENTENCE` | Sentence-ending punctuation |
| `LIBXS_LEXEME_QUESTION` | Question mark or question word (default rules) |
| `LIBXS_LEXEME_STOP` | Stop word (default rules) |
| `LIBXS_LEXEME_ENTITY` | Uppercase-initial word (default rules) |
| `LIBXS_LEXEME_BREAK` | Preceded by whitespace (starts a source word) |

```C
typedef struct libxs_lexeme_info_t {
  unsigned int id;
  size_t length;
  unsigned int flags;
  int is_word, is_number, is_punct, has_break, is_sentence;
  int is_question, is_stop, is_entity, is_markup;
} libxs_lexeme_info_t;

void libxs_lexeme_info(const libxs_lexeme_t* lexeme,
  libxs_lexeme_info_t* info);
size_t libxs_lexeme_word_next(const libxs_lexeme_t* lexemes,
  size_t nlexemes, size_t pos);
int libxs_lexeme_is_word_char(const unsigned char* text, size_t size,
  int* length);

size_t libxs_lexeme_len(const libxs_lexeme_t* lexeme);           /* inline */
int libxs_lexeme_has_break(const libxs_lexeme_t* lexeme);        /* inline */
int libxs_lexeme_is_sentence_end(const libxs_lexeme_t* lexeme);  /* inline */
```

- `info` decodes all flags of a lexeme.
- `word_next` returns the number of lexemes of the source word at `pos` (up to
  the next lexeme with `LIBXS_LEXEME_BREAK`).
- `is_word_char` returns non-zero if `text[0]` starts a word character (UTF-8
  letters included, encoded punctuation excluded); `length` (may be NULL)
  receives its byte count. Use it instead of `ctype` when scanning words.

A lexeme stream is a growable array (`libxs_lexeme_stream_t` with `data`,
`size`, `capacity`):

```C
void libxs_lexeme_stream_init(libxs_lexeme_stream_t* stream);
int libxs_lexeme_stream_reserve(libxs_lexeme_stream_t* stream,
  size_t capacity);
int libxs_lexeme_stream_push(libxs_lexeme_stream_t* stream,
  const libxs_lexeme_t* lexeme);
void libxs_lexeme_stream_release(libxs_lexeme_stream_t* stream);
```

`release` frees the memory, not the struct. `reserve` and `push` return
`EXIT_SUCCESS` or `EXIT_FAILURE`.

## Lexicon

```C
libxs_lexicon_t* libxs_lexicon_create(void);
void libxs_lexicon_destroy(libxs_lexicon_t* lexicon);
unsigned int libxs_lexicon_size(const libxs_lexicon_t* lexicon);
unsigned int libxs_lexicon_id(libxs_lexicon_t* lexicon,
  const char* text, int length, unsigned int flags, int create);
const char* libxs_lexicon_text(const libxs_lexicon_t* lexicon,
  unsigned int id, int* length, unsigned int* flags);
unsigned int libxs_lexicon_count(const libxs_lexicon_t* lexicon,
  unsigned int id);
int libxs_lexicon_save(const libxs_lexicon_t* lexicon,
  void* buffer, size_t* size);
libxs_lexicon_t* libxs_lexicon_load(const void* buffer, size_t size);
```

Persistent vocabulary of normalized text; id 0 is reserved for unknown text.

- `destroy` accepts NULL. `size` excludes id 0.
- `id` maps text to its id; a non-zero `create` interns missing text, otherwise
  missing text yields 0.
- `text` returns the text of an id (not terminated, length via `length`) and its
  flags, or NULL.
- `count` returns how often the text was interned (0 for an unknown id).
- `save` follows `libxs_registry_save`: pass `buffer = NULL` to query the size,
  `*size` is the capacity on input and the bytes written on output.
- `load` returns NULL on failure, including a vocabulary written by a different
  library version.

## Rules

Rules are fixed-size records that select a built-in template, supply an
argument, and name an action. They can be stored in a registry and thereby
serialized.

```C
typedef struct libxs_lexrule_t {
  unsigned char tmpl;
  unsigned char action;
  unsigned short flags;
  unsigned int argument;
  unsigned char pad[8];
} libxs_lexrule_t;

typedef struct libxs_lexrule_ctx_t {
  const unsigned char* text;
  int length;
  unsigned int flags;
  unsigned int hash;
} libxs_lexrule_ctx_t;

unsigned int libxs_lexrule_eval(const libxs_lexrule_ctx_t* ctx,
  const libxs_lexrule_t* rules, int nrules);
unsigned int libxs_lexrule_wordhash(
  const unsigned char* word, int len);
int libxs_lexrule_load(const libxs_registry_t* registry,
  libxs_lexrule_t* rules, int max_rules);
int libxs_lexrule_save(libxs_registry_t* registry,
  const libxs_lexrule_t* rules, int nrules);
int libxs_lexrule_defaults(libxs_lexrule_t* rules, int max_rules);
```

Lexical rules set (`LIBXS_LRULE_SET`) or clear (`LIBXS_LRULE_CLEAR`) the rule's
`flags` on a matching lexeme; `eval` returns the resulting flags. Templates are
`LIBXS_LRULE_WORD_HASH` (normalized word by `libxs_lexrule_wordhash`),
`LIBXS_LRULE_WORD_INITIAL_UPPER` (original spelling starts uppercase), and
`LIBXS_LRULE_PUNCT_CHAR` (punctuation by character).

`load` returns the number of rules read from the registry (keys prefixed
`LRULE:`), `save` returns `EXIT_SUCCESS` or `EXIT_FAILURE`, and `defaults`
fills in the built-in rules and returns their count.
