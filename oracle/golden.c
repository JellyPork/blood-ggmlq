// Prints golden hashes from ggml itself, for ggmlq/golden_tests.blood.
// Inputs come from a xorshift generator that the tests repeat, so no fixture files are needed.
// Build and run with oracle/golden.sh.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"

enum { BLOCKS = 64 };

static uint64_t state;
static uint32_t next(void) {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return (uint32_t)(state >> 32);
}
static uint64_t fnv(const void *p, size_t n) {
    const uint8_t *b = p; uint64_t h = 0xcbf29ce484222325u;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3u; }
    return h;
}
// Every third block of 32 is wide-range, every third is small decimals, the rest repeat few values.
static void floats(float *x, size_t n, uint64_t seed) {
    state = seed;
    for (size_t i = 0; i < n; i++) {
        uint32_t r = next();
        switch (i / 32 % 3) {
            case 0: { uint32_t u = (r & 0x807fffffu) | ((110 + next() % 30) << 23); memcpy(&x[i], &u, 4); break; }
            case 1: x[i] = (float)((int32_t)(r % 2001) - 1000) / 100.0f; break;
            default: x[i] = (float)((int32_t)(r % 3) - 1); break;
        }
    }
}
// Random bytes are valid codes in every format; only the f16 scales need to be finite.
static void blocks(uint8_t *b, size_t bytes, size_t s0, size_t s1, uint64_t seed) {
    state = seed;
    for (size_t i = 0; i < bytes * BLOCKS; i++) b[i] = (uint8_t)next();
    for (size_t i = 0; i < BLOCKS; i++) { b[i*bytes + s0 + 1] &= 0xbf; b[i*bytes + s1 + 1] &= 0xbf; }
}

void ggml_vec_dot_q4_0_q8_0(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_q8_0_q8_0(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_q4_K_q8_K(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void quantize_row_q8_0(const float *, void *, int64_t);
void quantize_row_q8_K(const float *, void *, int64_t);
void ggml_cpu_init(void);

int main(void) {
    static const struct { const char *name; enum ggml_type t; size_t s0, s1; int encode; } F[] = {
        {"F16", GGML_TYPE_F16, 0, 0, 1}, {"BF16", GGML_TYPE_BF16, 0, 0, 1},
        {"Q4_0", GGML_TYPE_Q4_0, 0, 0, 1}, {"Q4_1", GGML_TYPE_Q4_1, 0, 2, 1},
        {"Q5_0", GGML_TYPE_Q5_0, 0, 0, 1}, {"Q5_1", GGML_TYPE_Q5_1, 0, 2, 1},
        {"Q8_0", GGML_TYPE_Q8_0, 0, 0, 1}, {"Q2_K", GGML_TYPE_Q2_K, 80, 82, 0},
        {"Q3_K", GGML_TYPE_Q3_K, 108, 108, 0}, {"Q4_K", GGML_TYPE_Q4_K, 0, 2, 0},
        {"Q5_K", GGML_TYPE_Q5_K, 0, 2, 0}, {"Q6_K", GGML_TYPE_Q6_K, 208, 208, 0},
        {"TQ1_0", GGML_TYPE_TQ1_0, 52, 52, 0}, {"TQ2_0", GGML_TYPE_TQ2_0, 64, 64, 0},
    };
    static uint8_t raw[256 * BLOCKS * 4], enc[256 * BLOCKS * 4];
    static float x[256 * BLOCKS], y[256 * BLOCKS];
    struct ggml_init_params ip = {1 << 20, NULL, true};
    ggml_free(ggml_init(ip)); // fills ggml's f16 table
    ggml_cpu_init();
    for (size_t i = 0; i < sizeof F / sizeof *F; i++) {
        const struct ggml_type_traits *tt = ggml_get_type_traits(F[i].t);
        size_t el = tt->blck_size, by = tt->type_size, n = el * BLOCKS;
        blocks(raw, by, F[i].s0, F[i].s1, 1000 + F[i].t);
        tt->to_float(raw, y, n);
        printf("%s %zu %zu decode %016llx", F[i].name, F[i].s0, F[i].s1, (unsigned long long)fnv(y, n * 4));
        if (F[i].encode) {
            floats(x, 32 * BLOCKS, 77);
            if (F[i].t == GGML_TYPE_BF16) ggml_fp32_to_bf16_row_ref(x, (void *)enc, 32 * BLOCKS);
            else tt->from_float_ref(x, enc, 32 * BLOCKS);
            printf(" encode %016llx", (unsigned long long)fnv(enc, 32 * BLOCKS / el * by));
        }
        puts("");
    }
    // Rows of 2048 values times one vector.
    enum { N = 2048 };
    floats(x, N, 99);
    static uint8_t a[N * 2]; float s;
    static const struct { const char *name; size_t bytes, el, s1; } D[] = {{"Q8_0", 34, 32, 0}, {"Q4_0", 18, 32, 0}, {"Q4_K", 144, 256, 2}};
    for (int d = 0; d < 3; d++) {
        blocks(raw, D[d].bytes, 0, D[d].s1, 555);
        if (d == 2) { quantize_row_q8_K(x, a, N); ggml_vec_dot_q4_K_q8_K(N, &s, 0, raw, 0, a, 0, 1); }
        else { quantize_row_q8_0(x, a, N); (d ? ggml_vec_dot_q4_0_q8_0 : ggml_vec_dot_q8_0_q8_0)(N, &s, 0, raw, 0, a, 0, 1); }
        uint32_t u; memcpy(&u, &s, 4);
        printf("%s dot %08x (%g)\n", D[d].name, u, s);
    }
}
