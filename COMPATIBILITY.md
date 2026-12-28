# Compatibility

| ggmlq | Blood | Checked on |
|---|---|---|
| 0.1.1 | 0.0.26 | Linux x86-64 (Arch, glibc 2.44, Clang 23), Intel i5-11400H |
| 0.1.0 | 0.0.23 | Linux x86-64 (Arch, glibc 2.44, Clang 23), Intel i5-11400H |

Blood has no backward compatibility before 1.0, so expect each Blood release to need a new `ggmlq`
release. `workspace.blood` pins the compiler that this version was tested with.

macOS, arm64, Windows and WebAssembly are untested. They may work, because the library uses no system
services and only portable `std.simd` calls.

The tests compare with ggml at llama.cpp commit `d5805a310531ead22814f7be4c148252bb0bcb4b`.

Until 1.0, any release of `ggmlq` can change its API. The changelog says what changed.
