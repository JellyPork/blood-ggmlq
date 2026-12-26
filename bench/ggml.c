// The rival of bench/main.blood: the same rows and method, with ggml's own functions.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "ggml.h"

enum { N = 65536, COLS = 1024, TRIALS = 400 };

void ggml_vec_dot_q4_0_q8_0(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_q8_0_q8_0(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_q4_K_q8_K(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void quantize_row_q8_0(const float *, void *, int64_t);
void quantize_row_q8_K(const float *, void *, int64_t);
void ggml_cpu_init(void);

static uint8_t src[N * 2];
static float out[N];

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}
static void fill(enum ggml_type f, size_t s0, size_t s1) {
    uint64_t s = 42;
    size_t bytes = ggml_type_size(f), blocks = N / ggml_blck_size(f);
    for (size_t i = 0; i < blocks * bytes; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        src[i] = (uint8_t)(s >> 32);
    }
    for (size_t i = 0; i < blocks; i++) src[i * bytes + s0 + 1] = src[i * bytes + s1 + 1] = 0x24;
}
static void report(const char *what, const char *name, uint64_t ns) {
    printf("ggml\t%s %s\t%g\n", what, name, (double)ns / N);
}
static void decode(const char *name, enum ggml_type f, size_t s0, size_t s1) {
    fill(f, s0, s1);
    ggml_to_float_t to_float = ggml_get_type_traits(f)->to_float;
    uint64_t best = UINT64_MAX;
    for (int i = 0; i < TRIALS; i++) {
        uint64_t start = now();
        to_float(src, out, N);
        uint64_t t = now() - start;
        if (t < best) best = t;
    }
    report("decode", name, best);
}
typedef void (*dot_fn)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
static void product(const char *name, enum ggml_type f, size_t s1, dot_fn dot, void (*quantize)(const float *, void *, int64_t)) {
    fill(f, 0, s1);
    static float x[COLS];
    static uint8_t a[COLS * 2];
    for (int i = 0; i < COLS; i++) x[i] = (float)(i * 7919 % 2001) / 100.0f - 10.0f;
    quantize(x, a, COLS);
    size_t row = ggml_row_size(f, COLS);
    uint64_t best = UINT64_MAX;
    for (int i = 0; i < TRIALS * 4; i++) {
        uint64_t start = now();
        for (int r = 0; r < N / COLS; r++) dot(COLS, &out[r], 0, src + r * row, 0, a, 0, 1);
        uint64_t t = now() - start;
        if (t < best) best = t;
    }
    report("dot", name, best);
}
int main(void) {
    ggml_free(ggml_init((struct ggml_init_params){1 << 20, NULL, true}));
    ggml_cpu_init();
    decode("Q8_0", GGML_TYPE_Q8_0, 0, 0);
    decode("Q4_0", GGML_TYPE_Q4_0, 0, 0);
    decode("Q5_0", GGML_TYPE_Q5_0, 0, 0);
    decode("Q2_K", GGML_TYPE_Q2_K, 80, 82);
    decode("Q3_K", GGML_TYPE_Q3_K, 108, 108);
    decode("Q4_K", GGML_TYPE_Q4_K, 0, 2);
    decode("Q5_K", GGML_TYPE_Q5_K, 0, 2);
    decode("Q6_K", GGML_TYPE_Q6_K, 208, 208);
    product("Q8_0", GGML_TYPE_Q8_0, 0, ggml_vec_dot_q8_0_q8_0, quantize_row_q8_0);
    product("Q4_0", GGML_TYPE_Q4_0, 0, ggml_vec_dot_q4_0_q8_0, quantize_row_q8_0);
    product("Q4_K", GGML_TYPE_Q4_K, 2, ggml_vec_dot_q4_K_q8_K, quantize_row_q8_K);
}
