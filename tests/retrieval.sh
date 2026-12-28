#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2009-2026 Hans Pabst                                          #
# Copyright (c) 2009-2026 Intel Corporation                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Answers from the project's own documentation: an identifier asked for leads
# to the passage that declares it, and a question the documentation does not
# cover is left without an answer rather than given the nearest passage.
set -eo pipefail

HERE=$(cd "$(dirname "$0")" && pwd -P)
ROOT="${HERE}/.."

# a prerequisite this build tree need not carry, see tests/test.sh
skip() {
  >&2 echo "$1"
  exit 0
}

# a CMake build tree holds the executable, and the source tree the documentation
if [ ! -d "${ROOT}/documentation" ] && [ -e "${ROOT}/CMakeCache.txt" ]; then
  ROOT=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "${ROOT}/CMakeCache.txt")
fi
FIXTURE="${ROOT}/samples/retrieval/questions.txt"

cd "${HERE}/../samples/retrieval" 2>/dev/null \
  || skip "no samples/retrieval to test"
if [ ! -x ./retrieval.x ]; then skip "./retrieval.x is not built"; fi
if [ ! -e "${FIXTURE}" ] || [ ! -e "${ROOT}/documentation/index.md" ]; then
  skip "no documentation to answer from"
fi

./retrieval.x -e "${FIXTURE}" "${ROOT}"/documentation/*.md

# an answer cites where it stands, and a question off the subject gets none
OUT=$(echo "What does libxs_timer_tick do?" \
  | ./retrieval.x "${ROOT}"/documentation/*.md)
if ! echo "${OUT}" | grep -q "^citation: .*libxs_timer\.md:[0-9]*), confidence"; then
  echo "an answer came without its citation"
  echo "${OUT}" | tail -3
  exit 1
fi
OUT=$(echo "What is the capital of France?" \
  | ./retrieval.x "${ROOT}"/documentation/*.md)
if ! echo "${OUT}" | grep -q "^No answer in the given files"; then
  echo "a question off the subject was answered"
  echo "${OUT}" | tail -3
  exit 1
fi

echo "OK"
