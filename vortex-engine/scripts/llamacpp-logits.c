// Logits from llama.cpp for a schedule of batches: the reference side of the parity harness
// (crates/engine-backend/tests/llamacpp_parity.rs). llama.cpp is the check, not a dependency:
// this program is built by hand against a llama.cpp build tree and is never linked into the
// engine.
//
// Build (macOS, a llama.cpp build with its default Metal and BLAS backends):
//   L=<llama.cpp>; B=$L/build
//   cc -O1 -Wno-deprecated-declarations -I$L/include -I$L/ggml/include \
//      scripts/llamacpp-logits.c $B/src/libllama.a $B/ggml/src/libggml.a \
//      $B/ggml/src/libggml-cpu.a $B/ggml/src/ggml-blas/libggml-blas.a \
//      $B/ggml/src/ggml-metal/libggml-metal.a $B/ggml/src/libggml-base.a \
//      -framework Accelerate -framework Metal -framework Foundation -lc++ -o llamacpp-logits
//
// Run:
//   llamacpp-logits <model.gguf> <schedule.txt> <out.f32>
//
// The schedule has one batch per line; each entry of a batch is `token,position,sequence,out`,
// separated by spaces. Entries with out = 1 have their logits written, in order, as
// little-endian f32 (vocabulary-size floats each). Blank lines are skipped.
//
// llama.cpp runs on its CPU device only, with no GPU layers, keys and values in f32 and flash
// attention off, so that what is compared is the arithmetic of the forward pass.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml-backend.h"
#include "llama.h"

#define MAX_ENTRIES 4096

static void quiet(enum ggml_log_level level, const char *text, void *user) {
    (void)user;
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <model.gguf> <schedule.txt> <out.f32>\n", argv[0]);
        return 2;
    }
    llama_log_set(quiet, NULL);
    llama_backend_init();

    ggml_backend_dev_t devices[2] = {ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), NULL};
    if (!devices[0]) {
        fprintf(stderr, "no CPU device\n");
        return 1;
    }
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.devices = devices;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = MAX_ENTRIES;
    cp.n_ubatch = MAX_ENTRIES;
    cp.n_seq_max = 8;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.no_perf = true;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "cannot make a context\n");
        return 1;
    }
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    FILE *sched = fopen(argv[2], "r");
    FILE *out = fopen(argv[3], "wb");
    if (!sched || !out) {
        perror("open");
        return 1;
    }
    struct llama_batch batch = llama_batch_init(MAX_ENTRIES, 0, 1);
    static char line[1 << 20];
    int batches = 0, rows = 0;
    while (fgets(line, sizeof line, sched)) {
        batch.n_tokens = 0;
        for (char *tok = strtok(line, " \t\r\n"); tok; tok = strtok(NULL, " \t\r\n")) {
            int token, pos, seq, want;
            if (sscanf(tok, "%d,%d,%d,%d", &token, &pos, &seq, &want) != 4) {
                fprintf(stderr, "bad entry `%s` in batch %d\n", tok, batches);
                return 1;
            }
            if (batch.n_tokens == MAX_ENTRIES) {
                fprintf(stderr, "batch %d has more than %d entries\n", batches, MAX_ENTRIES);
                return 1;
            }
            const int i = batch.n_tokens++;
            batch.token[i] = token;
            batch.pos[i] = pos;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = seq;
            batch.logits[i] = (int8_t)want;
        }
        if (batch.n_tokens == 0) {
            continue;
        }
        const int32_t rc = llama_decode(ctx, batch);
        if (rc != 0) {
            fprintf(stderr, "llama_decode returned %d on batch %d\n", rc, batches);
            return 1;
        }
        for (int i = 0; i < batch.n_tokens; i++) {
            if (!batch.logits[i]) {
                continue;
            }
            const float *logits = llama_get_logits_ith(ctx, i);
            if (!logits) {
                fprintf(stderr, "no logits for entry %d of batch %d\n", i, batches);
                return 1;
            }
            fwrite(logits, sizeof(float), (size_t)vocab, out);
            rows++;
        }
        batches++;
    }
    fclose(out);
    fclose(sched);
    printf("%d batches, %d rows of %d logits\n", batches, rows, vocab);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
