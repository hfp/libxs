# Retrieval Sample

The sample answers a question from Markdown files with the passage that covers
it best, the heading above that passage, and the file and line it starts at.
If no passage covers enough of the question, it says so instead of answering.

## Build

```bash
cd ../..
make PEDANTIC=2
make -C samples/retrieval PEDANTIC=2
```

Building the library first is optional: without it, the sample compiles
header-only.

## Usage

```bash
echo "What does libxs_hash do?" | ./retrieval.x ../../documentation/*.md
./retrieval.x -k 5 ../../documentation/*.md <questions
./retrieval.x -e questions.txt ../../documentation/*.md
```

Questions are read from stdin, one per line. The files are read at every start
and nothing is stored.

| Option    | Meaning                                                        |
|-----------|----------------------------------------------------------------|
| `-k N`    | List the N best passages (at most 32) instead of one answer    |
| `-c X`    | Confidence below which no answer is given (default 0.5)        |
| `-e FILE` | Check the questions of FILE and report per kind                |
| `-t`      | Print the terms of each question and their weights             |
| `-h`      | Print the usage                                                |

A passage is a paragraph, a table row, or a code block together with the
paragraph that follows it. An answer is the passage followed by one line with
the heading, the file and line, and the confidence. The confidence is the share
of the question that the passage covers, by the weight of its words: a rare word
weighs more than a common one, and a word the files do not contain weighs most.
A passage that declares the identifier asked for (a prototype, a `#define`, or
the first cell of a table row) is preferred over one that mentions it.

Only the words of the question are matched. A question that paraphrases the
files ("store" where they say "save") is usually not answered.

## Checking Answers

A line of the file given to `-e` is `kind|question|file|text`: the answer must
come from `file` and contain `text`, either of which may be empty.

| Kind | Meaning                                         |
|------|-------------------------------------------------|
| `I`  | The question names an identifier                |
| `P`  | The question paraphrases the passage            |
| `N`  | The files hold no answer and none may be given  |

A lowercase kind marks a known miss, which is reported and does not fail the
check. Lines starting with `#` are comments. The exit status is nonzero if a
line that is not a known miss fails. `questions.txt` holds such lines for the
documentation of LIBXS.
