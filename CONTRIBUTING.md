# Contributing

Issues and pull requests are welcome.

1. Install Blood 0.0.23 and Clang 16 or newer, then run `blood pkg fetch`.
2. Make the change, with a test that fails without it.
3. Run the same checks as CI: `blood check && blood lint && blood test && blood test --release --skip-tag property`.

A new format or kernel needs a hash from ggml in `golden_tests.blood`. Add it to `oracle/golden.c`,
and don't copy the hash from this package's own output. If a change is about speed, include the output
of `bench/run.sh` from before and after.

Keep `ggmlq/` free of capabilities, FFI and dependencies. Report wrong output with the format, the
input bytes and what ggml gives.
