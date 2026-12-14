// A mixture of experts (stage 7 part C), as the CPU reference computes it
// (crates/engine-backend/src/cpu/mod.rs, `moe`):
//
//   1. the router's product (fused_dequant_gemv/gemm), then per token a softmax, the top k
//      experts (ties to the lower index; a NaN never replaces a pick), the weights normalised
//      and scaled (moe_route);
//   2. each chosen expert's SwiGLU on its token (fused_dequant_gemv with `indirect`);
//   3. per token, the experts' outputs times their weights added in increasing expert order,
//      the order the CPU adds them in, then the shared expert times sigmoid(gate . x)
//      (moe_shared_gate, moe_combine).
//
// Each token's result is computed from its own row only, so it does not depend on the batch.

struct MoeParams {
    uint experts;
    uint k;
    uint tokens;
    uint hidden;
    uint normalize;
    float scale;
    uint has_shared;
    uint shared_gate_offset;  // in floats, into the vectors buffer
};

// One thread per token.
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

// sigmoid(gate . x) per token: one thread per token, the dot product in column order.
kernel void moe_shared_gate(
    constant MoeParams &p [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *vectors [[buffer(2)]],
    device float *gates [[buffer(3)]],
    uint id [[thread_position_in_grid]])
{
    if (id >= p.tokens) {
        return;
    }
    device const float *xt = x + ulong(id) * p.hidden;
    device const float *g = vectors + p.shared_gate_offset;
    float dot = 0.0f;
    for (uint i = 0; i < p.hidden; i++) {
        dot = fma(g[i], xt[i], dot);
    }
    gates[id] = 1.0f / (1.0f + exp(-dot));
}

// out[t] = sum_j w[t][j] * expert_out[t * k + j] (+ gate[t] * shared[t]). One thread per
// (element, token).
kernel void moe_combine(
    constant MoeParams &p [[buffer(0)]],
    device const float *expert_out [[buffer(1)]],
    device const float *pick_weights [[buffer(2)]],
    device const float *shared_out [[buffer(3)]],
    device const float *gates [[buffer(4)]],
    device float *out [[buffer(5)]],
    uint2 id [[thread_position_in_grid]])
{
    if (id.x >= p.hidden || id.y >= p.tokens) {
        return;
    }
    float acc = 0.0f;
    for (uint j = 0; j < p.k; j++) {
        ulong row = ulong(id.y) * p.k + j;
        acc = fma(pick_weights[row], expert_out[row * p.hidden + id.x], acc);
    }
    if (p.has_shared != 0u) {
        acc = fma(gates[id.y], shared_out[ulong(id.y) * p.hidden + id.x], acc);
    }
    out[ulong(id.y) * p.hidden + id.x] = acc;
}
