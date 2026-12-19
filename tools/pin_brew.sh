#!/bin/sh
# Pins the libraries the C++ build links against, so `brew upgrade` can't move them.
set -eu
for formula in cmake ninja eigen opencv ceres-solver googletest nlohmann-json; do
  brew pin "$formula"
done
brew list --pinned --versions
