# Oracle

These programs link ggml's own code, to check that `ggmlq` gives the same bits. You only need them to
add a format or to check the hashes. They need a llama.cpp build with shared libraries on an x86-64
CPU with AVX2:

```sh
cmake -S llama.cpp -B llama.cpp/build -DBUILD_SHARED_LIBS=ON && cmake --build llama.cpp/build
GGML=$PWD/llama.cpp oracle/golden.sh
```

`golden.sh` prints a line per format. The hashes are FNV-1a over the output bytes, and the inputs come
from a small generator that `golden_tests.blood` repeats.

## Real models

`compare.c` decodes each tensor of a file with ggml and with `ggmlq-cli`, and compares every byte. It
skips tensors of more than 20 million values to save memory.

```sh
cc -O1 -o compare oracle/compare.c -I$GGML/ggml/include -L$GGML/build/bin -lggml-base -Wl,-rpath,$GGML/build/bin
./compare model.gguf ./ggmlq-cli /tmp/tensor.f32
```

Results on 2026-12-26, with llama.cpp at `d5805a31`:

| File | Identical | Different | Skipped | Formats compared |
|---|---|---|---|---|
| Qwen3 0.6B, Q4_K | 309 | 0 | 1 | F32, Q4_K |
| Qwen3 0.6B, Q8_0 | 309 | 0 | 1 | F32, Q8_0 |
| Qwen3 0.6B, Q4_0 | 309 | 0 | 1 | F32, Q4_0 |
| A small Q2_K test model | 129 | 0 | 8 | F32, Q2_K, Q3_K, Q4_K |

Q5_K, Q6_K, the ternary formats and the remaining legacy formats were compared on generated blocks
only.
