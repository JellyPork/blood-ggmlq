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

2026-12-26, Intel i5-11400H laptop, `powersave` governor, other programs open. Blood 0.0.23 with
Clang 23.1.5; llama.cpp `d5805a31` with GCC 16.2.1, `-O3` and `GGML_NATIVE=ON`. Nanoseconds per value,
best of 10 runs. A ratio under 1 means `ggmlq` was faster.

| Operation | ggmlq | ggmlq, native | ggml | Ratio | Ratio, native |
|---|---|---|---|---|---|
| Decode Q2_K | 0.182 | 0.178 | 0.592 | 0.31 | 0.30 |
| Decode Q3_K | 0.249 | 0.245 | 0.201 | 1.24 | 1.22 |
| Decode Q4_0 | 0.115 | 0.113 | 0.119 | 0.97 | 0.95 |
| Decode Q4_K | 0.150 | 0.143 | 0.124 | 1.21 | 1.16 |
| Decode Q5_0 | 0.569 | 0.552 | 0.794 | 0.72 | 0.70 |
| Decode Q5_K | 0.176 | 0.168 | 0.171 | 1.03 | 0.98 |
| Decode Q6_K | 0.213 | 0.210 | 0.844 | 0.25 | 0.25 |
| Decode Q8_0 | 0.120 | 0.117 | 0.106 | 1.12 | 1.10 |
| Product Q4_0 | 0.086 | 0.058 | 0.039 | 2.19 | 1.44 |
| Product Q4_K | 0.097 | 0.050 | 0.028 | 3.50 | 1.79 |
| Product Q8_0 | 0.086 | 0.052 | 0.034 | 2.55 | 1.49 |

## What the numbers mean

An engine spends most of its time on products, and ggml's hand-written kernels are faster there. In the
default build, Blood 0.0.23 expands `usdot` into widening multiplications. With `BLOOD_CPU=native` it
uses `vpdpbusd`, which closes part of the gap.

ggml's decoders are plain C that the compiler vectorizes, and engines rarely depend on them. Decoding
faster than ggml won't make a model run faster.

I only measured one machine, so run it on yours before you rely on these numbers.
