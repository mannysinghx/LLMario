// Test only (stage 8): the stage 7 `moe_route`, one thread per token, kept as the reference
// the SIMD-group kernel in shaders/metal/moe.metal must match bit for bit. The test compiles it
// in place of that kernel (`Gpu::with_source`); the backend never runs it.

kernel void moe_route(
    constant MoeParams &p [[buffer(0)]],
    device float *probs [[buffer(1)]],
    device uint *picks [[buffer(2)]],
    device float *pick_weights [[buffer(3)]],
    uint id [[thread_position_in_grid]])
{
    if (id >= p.tokens) {
        return;
    }
    device float *pr = probs + ulong(id) * p.experts;
    float max_score = -INFINITY;
    for (uint e = 0; e < p.experts; e++) {
        max_score = fmax(max_score, pr[e]);
    }
    float sum = 0.0f;
    for (uint e = 0; e < p.experts; e++) {
        float v = exp(pr[e] - max_score);
        pr[e] = v;
        sum += v;
    }
    float inv = 1.0f / sum;
    for (uint e = 0; e < p.experts; e++) {
        pr[e] *= inv;
    }
    device uint *pk = picks + ulong(id) * p.k;
    device float *pw = pick_weights + ulong(id) * p.k;
    for (uint j = 0; j < p.k; j++) {
        int best = -1;
        for (uint e = 0; e < p.experts; e++) {
            bool taken = false;
            for (uint i = 0; i < j; i++) {
                taken = taken || pk[i] == e;
            }
            if (taken) {
                continue;
            }
            if (best < 0 || pr[e] > pr[uint(best)]) {
                best = int(e);
            }
        }
        pk[j] = uint(best);
        pw[j] = pr[uint(best)];
    }
    if (p.normalize != 0u) {
        float total = 0.0f;
        for (uint j = 0; j < p.k; j++) {
            total += pw[j];
        }
        // As llama.cpp: the sum held at least 2^-14, the smallest normal half float.
        total = fmax(total, 6.103515625e-5f);
        for (uint j = 0; j < p.k; j++) {
            pw[j] /= total;
        }
    }
    if (p.scale != 1.0f) {
        for (uint j = 0; j < p.k; j++) {
            pw[j] *= p.scale;
        }
    }
    // In increasing expert order, the order the outputs are added in.
    for (uint j = 1; j < p.k; j++) {
        uint e = pk[j];
        float w = pw[j];
        uint i = j;
        while (i > 0u && pk[i - 1u] > e) {
            pk[i] = pk[i - 1u];
            pw[i] = pw[i - 1u];
            i--;
        }
        pk[i] = e;
        pw[i] = w;
    }
}
