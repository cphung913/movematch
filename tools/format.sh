#!/bin/sh
# clang-format over the C++ tree with the version locked in tools/uv.lock.
#   tools/format.sh           rewrite files
#   tools/format.sh --check   fail if anything would change (CI)
set -eu
cd "$(dirname "$0")/.."
mode="-i"
if [ "${1:-}" = "--check" ]; then mode="--dry-run -Werror"; fi
files=$(find include src apps tests -name '*.h' -o -name '*.hpp' -o -name '*.cpp')
if [ -z "$files" ]; then echo "no C++ files yet"; exit 0; fi
# shellcheck disable=SC2086
uv run --project tools --locked --only-group lint clang-format $mode $files
