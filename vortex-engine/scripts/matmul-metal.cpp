// Isolated llama.cpp Metal projections for the Vortex comparison.
#include "gguf.h"
#include "ggml.h"
#include "ggml-metal.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <vector>
#include <chrono>
#include <string>
#include <cassert>

int main(int argc, char **argv) {
    assert(argc >= 3);
    auto *g = gguf_init_from_file(argv[1], {true, nullptr});
    assert(g);
    if (std::string(argv[2]) == "--gate-offsets") {
        for (int layer : {0, 24}) {
            for (const char *projection : {"gate", "up"}) {
                std::string name = "blk." + std::to_string(layer) + ".ffn_" + projection + "_exps.weight";
                auto id = gguf_find_tensor(g, name.c_str());
                if (id < 0) return 4;
                auto *n = gguf_get_tensor_ne(g, id);
                if (n[0] != 2048 || n[1] != 512 || n[2] != 256 || n[3] != 1 ||
                    gguf_get_tensor_type(g, id) != (layer == 0 ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K)) return 5;
                printf("%zu\n", gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id));
            }
        }
        gguf_free(g);
        return 0;
    }
    assert(argc >= 4);
    FILE *file = fopen(argv[1], "rb");
    assert(file);
    auto backend = ggml_backend_metal_init();
    assert(backend);
    const int tokens = 511;
    for (int i = 3; i < argc; ++i) {
        const auto id = gguf_find_tensor(g, argv[i]);
        assert(id >= 0);
        const auto *n = gguf_get_tensor_ne(g, id);
        const auto type = gguf_get_tensor_type(g, id);
        const int k = n[2] == 1 ? 1 : 8;
        const int streams = k == 8 && n[0] == 512 ? 8 : 1;
        const size_t offset = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
        auto *ctx = ggml_init({4*1024*1024, nullptr, true});
        auto *w = ggml_new_tensor_3d(ctx, type, n[0], n[1], n[2]);
        auto *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n[0], streams, tokens);
        auto *picks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, tokens);
        auto *out = k == 1 ? ggml_mul_mat(ctx, w, ggml_reshape_2d(ctx, x, n[0], tokens))
                           : ggml_mul_mat_id(ctx, w, x, picks);
        auto *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buf && ggml_backend_supports_op(backend, out));
        std::vector<unsigned char> weights(ggml_nbytes(w));
        if (fseeko(file, offset, SEEK_SET) || fread(weights.data(), 1, weights.size(), file) != weights.size()) return 1;
        ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
        std::vector<float> inputs(ggml_nelements(x));
        for (size_t j = 0; j < inputs.size(); j++) inputs[j] = (int((j*71+j/7+17)%251)-125)/1024.f;
        ggml_backend_tensor_set(x, inputs.data(), 0, ggml_nbytes(x));
        std::vector<int32_t> ids(k*tokens);
        for (size_t j = 0; j < ids.size(); j++) ids[j] = ((j/8)*73 + (j%8)*37 + (j/64)*11)%256;
        ggml_backend_tensor_set(picks, ids.data(), 0, ggml_nbytes(picks));
        printf("%s %s %lld %lld %lld %zu", argv[i], ggml_type_name(type), n[0], n[1], n[2], offset);
        for (int rep = -3; rep < 15; ++rep) {
            auto start = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 2;
            ggml_backend_synchronize(backend);
            auto elapsed = std::chrono::steady_clock::now() - start;
            if (rep >= 0) printf(" %.3f", std::chrono::duration<double,std::micro>(elapsed).count());
        }
        puts("");
        fflush(stdout);
        std::vector<float> result(ggml_nelements(out));
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        auto *f = fopen((std::string(argv[2])+"/"+argv[i]).c_str(), "wb");
        if (!f || fwrite(result.data(), 4, result.size(), f) != result.size() || fclose(f)) return 3;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    gguf_free(g);
    fclose(file);
}
