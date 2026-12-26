# Compatibility

| ggmlq | Blood | Checked on |
|---|---|---|
| 0.1.0 | 0.0.23 | Linux x86-64 (Arch, glibc 2.44, Clang 23), Intel i5-11400H |

Blood has no backward compatibility before 1.0, so expect each Blood release to need a new `ggmlq`
release. `workspace.blood` pins the compiler that this version was tested with.

- **Other systems:** the code uses no system services and only portable `std.simd` calls. macOS,
  arm64, Windows and WebAssembly are untested.
- **ggml:** the formats are stable in GGUF files. The tests compare with ggml at llama.cpp commit
  `d5805a310531ead22814f7be4c148252bb0bcb4b`.
- **This package:** before 1.0, any 0.x release can change the API. The changelog says how.
