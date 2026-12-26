#!/bin/sh
# Usage: GGML=/path/to/llama.cpp bench/run.sh [ROUNDS]
# Alternates both programs and prints the best time per element, in nanoseconds, single-threaded.
# BLOOD_CPU=native also lets Blood use this machine's own instructions, as ggml's build does.
set -eu
cd "$(dirname "$0")/.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
cc -O2 -o "$out/ggml" bench/ggml.c -I"$GGML/ggml/include" -L"$GGML/build/bin" \
    -lggml-cpu -lggml-base -Wl,-rpath,"$GGML/build/bin"
blood build ggmlq_bench.main -o "$out/blood" >&2
i=0
while [ "$i" -lt "${1:-5}" ]; do
    "$out/blood"; "$out/ggml"
    i=$((i + 1))
done | sort -t "$(printf '\t')" -k1,1 -k2,2 -k3,3g | awk -F '\t' '
    !(($1, $2) in best) { best[$1, $2] = $3; if ($1 == "blood") names[++n] = $2 }
    END { print "operation\tggmlq\tggml\tratio"
          for (i = 1; i <= n; i++) { k = names[i]; b = best["blood", k]; g = best["ggml", k]
              printf "%s\t%.3f\t%.3f\t%.2f\n", k, b, g, b / g } }'
