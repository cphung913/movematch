#!/bin/sh
# clang-tidy over the C++ tree, using build/dev's compile commands. Local and non-blocking.
set -eu
cd "$(dirname "$0")/.."
[ -f build/dev/compile_commands.json ] || { echo "run: cmake --preset dev" >&2; exit 1; }
files=$(find src apps tests -name '*.cpp')
if [ -z "$files" ]; then echo "no C++ files yet"; exit 0; fi
# shellcheck disable=SC2086
uv run --project tools --locked --only-group lint clang-tidy -p build/dev \
  --extra-arg=-isysroot --extra-arg="$(xcrun --show-sdk-path)" $files
