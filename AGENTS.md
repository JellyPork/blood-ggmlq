# Working on ggmlq

Blood isn't Rust. Read `blood guide language` and `blood guide std` before you write any.

| Path | Holds |
|---|---|
| `ggmlq/format.blood` | Formats, sizes, errors |
| `ggmlq/decode.blood`, `encode.blood` | Conversions, one function per format |
| `ggmlq/dot.blood` | Integer products |
| `ggmlq/golden_tests.blood` | Hashes from ggml |
| `cli/` | Example program |
| `oracle/`, `bench/` | Comparisons with ggml, which need a llama.cpp build |

Run `blood pkg fetch` once in a new clone. Finish with `blood check && blood lint && blood test && blood test --release --skip-tag property`.

- Property tests take a `std.Tape`, which only runs in Blood's VM, so release runs skip that tag.
- Results must match ggml bit for bit, so the order of floating-point operations matters. Don't
  reorder, fuse or factor them.
- If a golden test fails, the code is wrong. Never paste a new hash from this package's output; only
  `oracle/golden.sh` makes them.
- Decoders copy blocks into fixed-size arrays because a bounds check per value stops LLVM from
  vectorizing. Check speed with `bench/run.sh` after changing one.
- Never write a speed claim without the output of `bench/run.sh`, the machine and the date.
