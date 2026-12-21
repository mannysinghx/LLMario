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

// One SIMD group per token (stage 8). The same results, bit for bit, as the one-thread kernel
// it replaced (kept in crates/engine-backend/src/metal/moe_route_serial.metal, which a test
// runs against this one):
//   - the largest score: fmax, which ignores NaNs, in any order (only a zero's sign can depend
//     on the order, and exp(x - 0) does not);
//   - the softmax's sum added in increasing expert order, each lane adding every value through
//     simd_shuffle, so all lanes hold the same sum;
//   - each of the k picks as the old scan made it: the first expert not yet taken if its
//     probability is a NaN, otherwise the largest probability that is not a NaN, ties to the
//     lower index;
//   - the weights normalised, scaled and sorted by lane 0, as before.
// A lane holds experts lane, lane + width, ...; which of them are taken is a bit each in a
// 64-bit mask, so a model may have at most 64 * width experts (checked when the backend loads).
kernel void moe_route(
    constant MoeParams &p [[buffer(0)]],
    device float *probs [[buffer(1)]],
    device uint *picks [[buffer(2)]],
    device float *pick_weights [[buffer(3)]],
    uint token [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    if (token >= p.tokens) {
        return;
    }
    const uint experts = p.experts;
    device float *pr = probs + ulong(token) * experts;
    float local_max = -INFINITY;
    for (uint e = lane; e < experts; e += width) {
        local_max = fmax(local_max, pr[e]);
    }
    const float max_score = simd_max(local_max);
    float sum = 0.0f;
    for (uint base = 0; base < experts; base += width) {
        const uint e = base + lane;
        float v = 0.0f;
        if (e < experts) {
            v = exp(pr[e] - max_score);
            pr[e] = v;
        }
        for (uint l = 0; l < width && base + l < experts; l++) {
            sum += simd_shuffle(v, ushort(l));
        }
    }
    const float inv = 1.0f / sum;
    for (uint e = lane; e < experts; e += width) {
        pr[e] *= inv;
    }
    device uint *pk = picks + ulong(token) * p.k;
    device float *pw = pick_weights + ulong(token) * p.k;
    // An index no expert has.
    const uint NONE = 0xFFFFFFFFu;
    ulong taken = 0;
    for (uint j = 0; j < p.k; j++) {
        uint first = NONE;
        float first_p = 0.0f;
        uint best = NONE;
        float best_p = -INFINITY;
        uint slot = 0;
        for (uint e = lane; e < experts; e += width, slot++) {
            if (((taken >> slot) & 1ul) != 0ul) {
                continue;
            }
            const float v = pr[e];
            if (first == NONE) {
                first = e;
                first_p = v;
            }
            if (!isnan(v) && (best == NONE || v > best_p)) {
                best = e;
                best_p = v;
            }
        }
        const uint first_all = simd_min(first);
        const float top = simd_max(best == NONE ? -INFINITY : best_p);
        const uint best_all = simd_min(best != NONE && best_p == top ? best : NONE);
        // The values come from the lanes that hold them (a lane's first and best are the
        // group's when the index is), not from memory other lanes wrote, and keep their bits
        // (simd_max may give +0 where the expert holds -0).
        const float first_all_p = simd_shuffle(first_p, ushort(first_all % width));
        const float best_all_p = simd_shuffle(best_p, ushort(best_all % width));
        const bool take_first = isnan(first_all_p);
        const uint pick = take_first ? first_all : best_all;
        if (pick % width == lane) {
            taken |= 1ul << (pick / width);
        }
        if (lane == 0u) {
            pk[j] = pick;
            pw[j] = take_first ? first_all_p : best_all_p;
        }
    }
    if (lane != 0u) {
        return;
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

// Columns of x and of the gate vector held in threadgroup memory at a time (8 KiB).
#define GATE_CHUNK 1024

// sigmoid(gate . x) per token, one SIMD group per token (stage 8). The dot product is the same
// fma chain, in column order, as the one-thread kernel it replaced (kept in
// crates/engine-backend/src/metal/moe_shared_gate_serial.metal, which a test runs against this
// one), so the gate has the same bits. The chain stays serial; what changed is the reading:
//   - the lanes copy GATE_CHUNK columns of x and of the gate vector into threadgroup memory,
//     side by side;
//   - lane 0 runs the chain over them, reading 16 columns into registers before their 16
//     steps, so no step waits on a read.
// Faster for one token (a step: 2,048 columns, 151 -> 29 us) and for 512 (131 -> 52 us).
kernel void moe_shared_gate(
    constant MoeParams &p [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *vectors [[buffer(2)]],
    device float *gates [[buffer(3)]],
    uint token [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    if (token >= p.tokens) {
        return;
    }
    device const float *xt = x + ulong(token) * p.hidden;
    device const float *g = vectors + p.shared_gate_offset;
    threadgroup float sg[GATE_CHUNK];
    threadgroup float sx[GATE_CHUNK];
    float dot = 0.0f;
    for (uint base = 0; base < p.hidden; base += GATE_CHUNK) {
        const uint n = min(uint(GATE_CHUNK), p.hidden - base);
        for (uint i = lane; i < n; i += width) {
            sg[i] = g[base + i];
            sx[i] = xt[base + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            uint i = 0;
            for (; i + 16u <= n; i += 16u) {
                // Read first, then add: the same steps, in the same order.
                float gv[16];
                float xv[16];
                for (uint u = 0; u < 16u; u++) {
                    gv[u] = sg[i + u];
                    xv[u] = sx[i + u];
                }
                for (uint u = 0; u < 16u; u++) {
                    dot = fma(gv[u], xv[u], dot);
                }
            }
            for (; i < n; i++) {
                dot = fma(sg[i], sx[i], dot);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        gates[token] = 1.0f / (1.0f + exp(-dot));
    }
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
