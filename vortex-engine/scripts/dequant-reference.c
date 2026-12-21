// Reference data for the decoder check (crates/engine-backend/tests/dequant_reference.rs):
// rows of one quantised tensor, decoded by llama.cpp's own ggml (`to_float`).
//
// Build against a llama.cpp build tree (its static libggml-base):
//   cc -O1 -I<llama.cpp>/ggml/include scripts/dequant-reference.c \
//      <llama.cpp>/build/ggml/src/libggml-base.a -lc++ -o dequant-reference
// Find a tensor's file, type and offset with `vortex inspect --model <first part> --tensors`
// (the GGUF type ids are those of ggml.h: q5_K 13, iq4_nl 20, q4_K 12, ...), then:
//   dequant-reference <part file> <type id> <offset> <columns> <out dir> <row>...
// It writes <out dir>/blocks.bin (the rows as stored), <out dir>/ref.f32 (ggml's floats) and
// <out dir>/type, the layout the test reads.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "ggml.h"

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s <file> <type id> <offset> <columns> <out dir> <row>...\n", argv[0]);
        return 2;
    }
    const int type = atoi(argv[2]);
    const long long offset = atoll(argv[3]);
    const long long cols = atoll(argv[4]);
    const struct ggml_type_traits *tt = ggml_get_type_traits((enum ggml_type)type);
    if (tt->blck_size <= 0 || cols % tt->blck_size != 0 || !tt->to_float) {
        fprintf(stderr, "type %d cannot decode rows of %lld columns\n", type, cols);
        return 2;
    }
    const long long row_bytes = cols / tt->blck_size * (long long)tt->type_size;
    char path[4096];
    FILE *in = fopen(argv[1], "rb");
    snprintf(path, sizeof path, "%s/blocks.bin", argv[5]);
    FILE *blocks = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/ref.f32", argv[5]);
    FILE *ref = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/type", argv[5]);
    FILE *ty = fopen(path, "w");
    if (!in || !blocks || !ref || !ty) {
        perror("open");
        return 1;
    }
    fprintf(ty, "%d\n", type);
    uint8_t *row = malloc((size_t)row_bytes);
    float *y = malloc((size_t)cols * sizeof(float));
    for (int i = 6; i < argc; i++) {
        const long long r = atoll(argv[i]);
        if (fseeko(in, offset + r * row_bytes, SEEK_SET) != 0 ||
            fread(row, 1, (size_t)row_bytes, in) != (size_t)row_bytes) {
            fprintf(stderr, "cannot read row %lld\n", r);
            return 1;
        }
        tt->to_float(row, y, cols);
        fwrite(row, 1, (size_t)row_bytes, blocks);
        fwrite(y, sizeof(float), (size_t)cols, ref);
    }
    fclose(blocks);
    fclose(ref);
    fclose(ty);
    printf("%s: %d rows of %lld values\n", tt->type_name, argc - 6, cols);
    return 0;
}
