// fused_dequant_gemm: `y[t][r] = (row r of W) . x[t] (+ bias[r])` for many tokens at once,
// decoding W from its stored format once for all of them. One kernel per format. The backend
// uses these for all but small batches and fused_dequant_gemv for those; the two give
// the same bits (the order of summation is in dequant.metal).
//
// One threadgroup of 128 threads computes a tile of GEMM_ROWS rows by GEMM_TOKENS tokens, 32
// columns at a time:
//
//   1. every thread decodes sixteen weights of one row into threadgroup memory (`sa`) and
//      copies eight activations of one token (`sb`): the tile's weights are decoded once, not
//      once per token;
//   2. every thread adds the 32 columns to its own 4 rows by 4 tokens of the tile.

#define GEMM_ROWS 64
#define GEMM_TOKENS 32
#define GEMM_THREADS 128

#define GEMM_KERNEL(NAME, DEQ)                                                                         \
kernel void NAME(                                                                                      \
    constant GemvParams &p [[buffer(0)]],                                                              \
    device const uchar *weights [[buffer(1)]],                                                         \
    device const float *x [[buffer(2)]],                                                               \
    device float *y [[buffer(3)]],                                                                     \
    device const float *vectors [[buffer(4)]],                                                         \
    uint3 tile [[threadgroup_position_in_grid]],                                                       \
    ushort thread_id [[thread_index_in_threadgroup]])                                                  \
{                                                                                                      \
    /* sa[row][column of the 32]; sb[token / 4][column of the 32][token % 4]. */                       \
    threadgroup float sa[GEMM_ROWS * 32];                                                              \
    threadgroup float sb[GEMM_TOKENS * 32];                                                            \
    uint r0 = tile.x * GEMM_ROWS;                                                                      \
    uint t0 = tile.y * GEMM_TOKENS;                                                                    \
    uint nr = min(p.rows - r0, uint(GEMM_ROWS));                                                       \
    uint nt = min(p.tokens - t0, uint(GEMM_TOKENS));                                                   \
    /* This thread decodes columns 16 * w_half .. + 16 of the 32 for row w_row, and copies */          \
    /* columns 8 * x_octet .. + 8 of token x_token. */                                                 \
    uint w_row = thread_id / 2u;                                                                       \
    uint w_half = thread_id % 2u;                                                                      \
    uint x_token = thread_id / 4u;                                                                     \
    uint x_octet = thread_id % 4u;                                                                     \
    bool has_row = w_row < nr;                                                                         \
    bool has_token = x_token < nt;                                                                     \
    device const uchar *row = weights + p.weight_offset                                                \
        + ulong(r0 + (has_row ? w_row : 0u)) * p.row_bytes;                                            \
    device const float *xs = x + ulong(t0 + (has_token ? x_token : 0u)) * p.cols;                      \
    /* Its part of the tile: rows my_row .. + 4, tokens 4 * my_quad .. + 4. */                         \
    uint my_row = 4u * (thread_id % 16u);                                                              \
    uint my_quad = thread_id / 16u;                                                                    \
    threadgroup const packed_float4 *a = (threadgroup const packed_float4 *)(sa + my_row * 32u);       \
    threadgroup const packed_float4 *b = (threadgroup const packed_float4 *)(sb + my_quad * 4u * 32u); \
    float4 total0 = float4(0.0f);                                                                      \
    float4 total1 = float4(0.0f);                                                                      \
    float4 total2 = float4(0.0f);                                                                      \
    float4 total3 = float4(0.0f);                                                                      \
    for (uint chunk0 = 0; chunk0 < p.cols; chunk0 += CHUNK) {                                          \
        float4 sum0 = float4(0.0f);                                                                    \
        float4 sum1 = float4(0.0f);                                                                    \
        float4 sum2 = float4(0.0f);                                                                    \
        float4 sum3 = float4(0.0f);                                                                    \
        /* The chunk's 32s of columns that start inside the row. */                                    \
        for (uint k0 = chunk0; k0 < min(chunk0 + CHUNK, p.cols); k0 += 32u) {                          \
            float v[16];                                                                               \
            uint c0 = k0 + 16u * w_half;                                                               \
            if (has_row && c0 < p.cols) {                                                              \
                DEQ(row, c0, 16u, p.cols, v);                                                          \
            } else {                                                                                   \
                for (uint i = 0; i < 16u; i++) {                                                       \
                    v[i] = 0.0f;                                                                       \
                }                                                                                      \
            }                                                                                          \
            /* The last 32 columns are no longer being read. */                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                           \
            for (uint i = 0; i < 16u; i++) {                                                           \
                sa[w_row * 32u + 16u * w_half + i] = v[i];                                             \
            }                                                                                          \
            for (uint i = 0; i < 8u; i++) {                                                            \
                uint c = 8u * x_octet + i;                                                             \
                sb[((x_token / 4u) * 32u + c) * 4u + x_token % 4u]                                     \
                    = (has_token && k0 + c < p.cols) ? xs[k0 + c] : 0.0f;                              \
            }                                                                                          \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                           \
            for (uint f = 0; f < 8u; f++) {                                                            \
                float4 w0 = float4(a[f]);                                                              \
                float4 w1 = float4(a[8u + f]);                                                         \
                float4 w2 = float4(a[16u + f]);                                                        \
                float4 w3 = float4(a[24u + f]);                                                        \
                for (uint i = 0; i < 4u; i++) {                                                        \
                    float4 xk = float4(b[4u * f + i]);                                                 \
                    sum0 = fma(float4(w0[i]), xk, sum0);                                               \
                    sum1 = fma(float4(w1[i]), xk, sum1);                                               \
                    sum2 = fma(float4(w2[i]), xk, sum2);                                               \
                    sum3 = fma(float4(w3[i]), xk, sum3);                                               \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
        total0 += sum0;                                                                                \
        total1 += sum1;                                                                                \
        total2 += sum2;                                                                                \
        total3 += sum3;                                                                                \
    }                                                                                                  \
    float4 totals[4] = {total0, total1, total2, total3};                                               \
    for (uint r = my_row; r < min(my_row + 4u, nr); r++) {                                             \
        float bias = p.has_bias != 0u ? vectors[p.bias_offset + r0 + r] : 0.0f;                        \
        for (uint t = 4u * my_quad; t < min(4u * my_quad + 4u, nt); t++) {                             \
            float acc = totals[r - my_row][t - 4u * my_quad];                                          \
            if (p.has_bias != 0u) {                                                                    \
                acc += bias;                                                                           \
            }                                                                                          \
            y[ulong(t0 + t) * p.rows + r0 + r] = acc;                                                  \
        }                                                                                              \
    }                                                                                                  \
}

GEMM_KERNEL(fused_dequant_gemm_f32, deq_f32)
GEMM_KERNEL(fused_dequant_gemm_f16, deq_f16)
GEMM_KERNEL(fused_dequant_gemm_bf16, deq_bf16)
GEMM_KERNEL(fused_dequant_gemm_q4_0, deq_q4_0)
GEMM_KERNEL(fused_dequant_gemm_q5_0, deq_q5_0)
GEMM_KERNEL(fused_dequant_gemm_q8_0, deq_q8_0)
GEMM_KERNEL(fused_dequant_gemm_q4_k, deq_q4_k)
GEMM_KERNEL(fused_dequant_gemm_q5_k, deq_q5_k)
GEMM_KERNEL(fused_dequant_gemm_q6_k, deq_q6_k)
