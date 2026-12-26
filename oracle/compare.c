// Decodes every tensor of a GGUF file with ggml, and compares each with `ggmlq-cli decode`.
// Usage: compare MODEL.gguf /path/to/ggmlq-cli SCRATCH_FILE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
#include "gguf.h"

enum { MAX_ELEMENTS = 20 * 1000 * 1000 }; // larger tensors are skipped, to bound memory

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    struct ggml_context *ctx = NULL;
    struct gguf_context *g = gguf_init_from_file(argv[1], (struct gguf_init_params){true, &ctx});
    FILE *in = fopen(argv[1], "rb");
    if (!g || !in) return 2;
    int same = 0, bad = 0, skipped = 0, seen[GGML_TYPE_COUNT] = {0};
    for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
        const char *name = gguf_get_tensor_name(g, i);
        struct ggml_tensor *t = ggml_get_tensor(ctx, name);
        size_t n = ggml_nelements(t), bytes = ggml_nbytes(t);
        if (n > MAX_ELEMENTS) { skipped++; continue; }
        void *raw = malloc(bytes);
        float *want = malloc(n * 4), *got = malloc(n * 4);
        fseeko(in, gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i), SEEK_SET);
        if (fread(raw, 1, bytes, in) != bytes) return 2;
        if (t->type == GGML_TYPE_F32) memcpy(want, raw, bytes);
        else ggml_get_type_traits(t->type)->to_float(raw, want, n);
        char cmd[4096];
        snprintf(cmd, sizeof cmd, "'%s' decode '%s' '%s' '%s'", argv[2], argv[1], name, argv[3]);
        FILE *f = system(cmd) == 0 ? fopen(argv[3], "rb") : NULL;
        int ok = f && fread(got, 4, n, f) == n && fgetc(f) == EOF && !memcmp(want, got, n * 4);
        if (f) fclose(f);
        if (ok) same++; else { bad++; printf("DIFFERENT %s (%s)\n", name, ggml_type_name(t->type)); }
        seen[t->type]++;
        free(raw); free(want); free(got);
    }
    printf("identical=%d different=%d skipped=%d", same, bad, skipped);
    for (int k = 0; k < GGML_TYPE_COUNT; k++) if (seen[k]) printf(" %s=%d", ggml_type_name(k), seen[k]);
    puts("");
    return bad != 0;
}
