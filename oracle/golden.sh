#!/bin/sh
# Usage: GGML=/path/to/llama.cpp oracle/golden.sh   (built with cmake -DBUILD_SHARED_LIBS=ON)
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
cc -O1 -o "$out/golden" "$here/golden.c" -I"$GGML/ggml/include" -L"$GGML/build/bin" \
    -lggml-cpu -lggml-base -Wl,-rpath,"$GGML/build/bin"
"$out/golden"
