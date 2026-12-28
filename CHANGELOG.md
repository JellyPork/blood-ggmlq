# Changelog

## 0.1.1 (2026-12-28)

Moved to Blood 0.0.26 and measured again. The library code is the same as in 0.1.0; one test helper
changed because Blood removed `std.bytes.Writer`.

## 0.1.0 (2026-12-26)

First version, for Blood 0.0.23.

- Decodes F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, TQ1_0 and TQ2_0.
- Encodes F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0.
- Multiplies Q8_0, Q4_0 and Q4_K rows by a vector in integers.
