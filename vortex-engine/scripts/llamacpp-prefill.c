// Matched Metal benchmark for llama.cpp b13132. See bench-grouped.sh.
// Each Vortex Driver::prompt_into submits N-1 prompt tokens and one
// logits-producing token. Synchronize after each, including the prompt body.
#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void read_ids(const char *path, llama_token *ids, int count, int vocab) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    for (int i = 0; i < count; ++i) {
        int id;
        if ((i && fgetc(f) != ',') || fscanf(f, "%d", &id) != 1 || id < 0 || id >= vocab) {
            fprintf(stderr, "invalid id %d in %s\n", i, path);
            exit(1);
        }
        ids[i] = id;
    }
    char extra;
    if (fscanf(f, " %c", &extra) != EOF) exit(1);
    fclose(f);
}

static void submit(struct llama_context *ctx, struct llama_batch b, const llama_token *ids,
                   int pos, int count, int logits) {
    b.n_tokens = count;
    for (int i = 0; i < count; ++i) {
        b.token[i] = ids[pos+i];
        b.pos[i] = pos+i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = logits && i == count-1;
    }
    if (llama_decode(ctx, b)) exit(1);
    llama_synchronize(ctx);
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    double setup = now();
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    struct llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 1;
    int vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));
    llama_token ids[2032];
    read_ids(argv[2], ids, 2000, vocab);
    read_ids(argv[3], ids+2000, 32, vocab);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 512;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    struct llama_context *ctx = llama_init_from_model(m, cp);
    if (!ctx) return 1;
    struct llama_batch b = llama_batch_init(512, 0, 1);
    printf("setup seconds %.6f\n", now()-setup);
    const char *env = getenv("VORTEX_REAL_REPEATS");
    const int repeats = env ? atoi(env) : 1;
    if (repeats < 1) return 2;
    for (int run = 0; run < repeats; ++run) {
        if (run) llama_memory_clear(llama_get_memory(ctx), false);
        double start = now();
        for (int pos = 0; pos < 2000; pos += 512) {
            int n = 2000-pos < 512 ? 2000-pos : 512;
            submit(ctx, b, ids, pos, n-1, 0);
            submit(ctx, b, ids, pos+n-1, 1, 1);
        }
        printf("prompt of 2000 tokens in %.6f s\n", now()-start);
        for (int i = 0; i <= 32; ++i) {
            if (i) submit(ctx, b, ids, 1999+i, 1, 1);
            const float *v = llama_get_logits_ith(ctx, 0);
            if (!v) return 1;
            int top = 0;
            for (int j = 0; j < vocab; ++j) {
                if (!isfinite(v[j])) return 1;
                if (v[j] > v[top]) top = j;
            }
            double sum = 0;
            for (int j = 0; j < vocab; ++j) sum += exp(v[j]-v[top]);
            if (run + 1 < repeats) {
                printf("repeat top %d logprob %.9f\n", top, -log(sum));
                break;
            }
            printf("{\"step\": %d, \"top\": %d, \"top_logprob\": %.9f}\n", i, top, -log(sum));
        }
    }
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
