# Benchmark

`run.sh` compares `ggmlq` with ggml on the same bytes, on one thread:

```sh
GGML=/path/to/llama.cpp bench/run.sh 10                  # Blood's default CPU target
BLOOD_CPU=native GGML=/path/to/llama.cpp bench/run.sh 10 # this machine's instructions
```

## Method

Both programs use the same 64 rows of 1,024 values, from a fixed random generator. The data fits in the
L2 cache, so memory speed hardly matters.

For decoding, `decode_into` runs against ggml's `to_float`, 400 times per run. For products, `matvec`
runs against `ggml_vec_dot_*` on each row, 1,600 times per run. Neither side's time includes quantizing
the vector.

The two programs take turns. Each number is the best time of all runs divided by 65,536 values, so
typical times are a bit higher.

## Results

2026-12-28, Intel i5-11400H laptop, `powersave` governor, other programs open. Blood 0.0.26 with
Clang 23.1.5; llama.cpp `d5805a31` with GCC 16.2.1, `-O3` and `GGML_NATIVE=ON`. Nanoseconds per value,
best of 10 runs. A ratio under 1 means `ggmlq` was faster.

| Operation | ggmlq | ggmlq, native | ggml | Ratio | Ratio, native |
|---|---|---|---|---|---|
| Decode Q2_K | 0.195 | 0.185 | 0.609 | 0.32 | 0.30 |
| Decode Q3_K | 0.267 | 0.251 | 0.206 | 1.30 | 1.19 |
| Decode Q4_0 | 0.118 | 0.124 | 0.125 | 0.95 | 0.97 |
| Decode Q4_K | 0.160 | 0.143 | 0.126 | 1.27 | 1.11 |
| Decode Q5_0 | 0.596 | 0.579 | 0.812 | 0.73 | 0.70 |
| Decode Q5_K | 0.184 | 0.172 | 0.175 | 1.05 | 0.96 |
| Decode Q6_K | 0.234 | 0.229 | 0.863 | 0.27 | 0.25 |
| Decode Q8_0 | 0.122 | 0.128 | 0.114 | 1.07 | 1.12 |
| Product Q4_0 | 0.086 | 0.061 | 0.041 | 2.11 | 1.41 |
| Product Q4_K | 0.103 | 0.053 | 0.028 | 3.69 | 1.78 |
| Product Q8_0 | 0.084 | 0.054 | 0.035 | 2.37 | 1.45 |

## What the numbers mean

An engine spends most of its time on products, and ggml's hand-written kernels are faster there. In the
default build, Blood 0.0.26 expands `usdot` into widening multiplications. With `BLOOD_CPU=native` it
uses `vpdpbusd`, which closes part of the gap.

ggml's decoders are plain C that the compiler vectorizes, and engines rarely depend on them. Decoding
faster than ggml won't make a model run faster.

I only measured one machine, so run it on yours before you rely on these numbers.
