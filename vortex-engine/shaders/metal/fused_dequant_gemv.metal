// fused_dequant_gemv: `y[t][r] = (row r of W) . x[t] (+ bias[r])` for a few tokens, decoding W
// from its stored format on the fly. One kernel per format. The backend uses these for
// batches of up to GEMV_TOKENS tokens and fused_dequant_gemm for larger ones; the two give
// the same bits (the order of summation is in dequant.metal).
//
// One threadgroup (one SIMD group) computes `group_rows` rows for up to GEMV_TOKENS tokens:
//
//   1. the (row, span) pairs are dealt out to the threads; a thread decodes a span's weights
//      once and sums it against every token's activations, into threadgroup memory;
//   2. the (row, token) pairs are dealt out likewise; a thread adds a row's spans in order.
//
// So a long row is shared by the whole group, and the weights are decoded once for all the
// group's tokens.

#define GEMV_TOKENS 8
// Span sums in threadgroup memory: group_rows * spans of a row * GEMV_TOKENS at most.
#define GEMV_PARTS 4096

#define GEMV_KERNEL(NAME, DEQ16)                                                          \
kernel void NAME(                                                                         \
    constant GemvParams &p [[buffer(0)]],                                                 \
    device const uchar *weights [[buffer(1)]],                                            \
    device const float *x [[buffer(2)]],                                                  \
    device float *y [[buffer(3)]],                                                        \
    device const float *vectors [[buffer(4)]],                                            \
    uint3 group [[threadgroup_position_in_grid]],                                         \
    ushort lane [[thread_index_in_threadgroup]])                                          \
{                                                                                         \
    threadgroup float part[GEMV_PARTS];                                                   \
    uint spans = (p.cols + SPAN - 1u) / SPAN;                                             \
    uint r0 = group.x * p.group_rows;                                                     \
    uint nr = min(p.rows - r0, p.group_rows);                                             \
    uint t0 = group.y * GEMV_TOKENS;                                                      \
    uint nt = min(p.tokens - t0, uint(GEMV_TOKENS));                                      \
    for (uint unit = lane; unit < nr * spans; unit += p.width) {                          \
        uint c0 = (unit % spans) * SPAN;                                                  \
        device const uchar *row = weights + p.weight_offset                               \
            + ulong(r0 + unit / spans) * p.row_bytes;                                     \
        float w[SPAN];                                                                    \
        DEQ16(row, c0, p.cols, w);                                                        \
        if (c0 + 16u < p.cols) {                                                          \
            DEQ16(row, c0 + 16u, p.cols, w + 16);                                         \
        } else {                                                                          \
            for (uint i = 16u; i < SPAN; i++) {                                           \
                w[i] = 0.0f;                                                              \
            }                                                                             \
        }                                                                                 \
        /* Past the end of the row the weights are zeros; the activation read there */   \
        /* is the row's last, and counts for nothing. */                                  \
        uint last = min(uint(SPAN), p.cols - c0) - 1u;                                    \
        for (uint t = 0; t < nt; t++) {                                                   \
            device const float *xs = x + ulong(t0 + t) * p.cols + c0;                     \
            float sum = 0.0f;                                                             \
            for (uint i = 0; i < SPAN; i++) {                                             \
                sum = fma(w[i], xs[min(i, last)], sum);                                   \
            }                                                                             \
            part[unit * GEMV_TOKENS + t] = sum;                                           \
        }                                                                                 \
    }                                                                                     \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                      \
    for (uint cell = lane; cell < nr * nt; cell += p.width) {                             \
        uint r = cell / nt;                                                               \
        uint t = cell % nt;                                                               \
        float acc = 0.0f;                                                                 \
        for (uint s = 0; s < spans; s++) {                                                \
            acc += part[(r * spans + s) * GEMV_TOKENS + t];                               \
        }                                                                                 \
        if (p.has_bias != 0u) {                                                           \
            acc += vectors[p.bias_offset + r0 + r];                                       \
        }                                                                                 \
        y[ulong(t0 + t) * p.rows + r0 + r] = acc;                                         \
    }                                                                                     \
}

GEMV_KERNEL(fused_dequant_gemv_f32, deq16_f32)
GEMV_KERNEL(fused_dequant_gemv_f16, deq16_f16)
GEMV_KERNEL(fused_dequant_gemv_bf16, deq16_bf16)
GEMV_KERNEL(fused_dequant_gemv_q4_0, deq16_q4_0)
GEMV_KERNEL(fused_dequant_gemv_q5_0, deq16_q5_0)
GEMV_KERNEL(fused_dequant_gemv_q8_0, deq16_q8_0)
GEMV_KERNEL(fused_dequant_gemv_q4_k, deq16_q4_k)
GEMV_KERNEL(fused_dequant_gemv_q6_k, deq16_q6_k)
