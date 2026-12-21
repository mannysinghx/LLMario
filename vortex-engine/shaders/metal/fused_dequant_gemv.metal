// fused_dequant_gemv: `y[t][r] = (row r of W) . x[t] (+ bias[r])` for a few tokens, straight
// from W's stored format. One kernel per format. The backend uses these for small batches
// and fused_dequant_gemm for larger ones; the two give the same bits (the order of summation
// is in dequant.metal).
//
// One threadgroup computes `group_rows` rows for one token:
//
//   1. the (row, chunk of columns) pairs are dealt out to the threads: one each, or, for a
//      row of more chunks than the threadgroup has threads, one row's in turns; a thread
//      decodes the chunk's weights of its row and sums them against the token's activations;
//      the sum goes to threadgroup memory;
//   2. the first threads take a row each and add its chunks in order.
//
// For a mixture of experts (`p.indirect`), the "tokens" are a token's chosen experts in turn:
// output row t uses the expert picks[t] and the input row t / x_div. The sums are those of a
// plain call on that expert and token, so a row does not depend on the others.

// The chunk sums go to threadgroup memory, `part`: group_rows * chunks floats. The backend
// sets its length for each call (stage 8): a fixed array large enough for the widest row
// (16 KiB) took that much of a GPU core's threadgroup memory for every threadgroup whatever it
// used, so few threadgroups ran at once: Qwen4's largest Q8_0 matrices read memory at 147 GB/s
// with it and 495 GB/s without (docs/MODEL_SUPPORT_PLAN.md, stage 8).

#define GEMV_KERNEL(NAME, DEQ)                                                             \
kernel void NAME(                                                                          \
    constant GemvParams &p [[buffer(0)]],                                                  \
    device const uchar *weights [[buffer(1)]],                                             \
    device const float *x [[buffer(2)]],                                                   \
    device float *y [[buffer(3)]],                                                         \
    device const float *vectors [[buffer(4)]],                                             \
    device const uint *picks [[buffer(5)]],                                                \
    threadgroup float *part [[threadgroup(0)]],                                            \
    uint3 group [[threadgroup_position_in_grid]],                                          \
    ushort thread_id [[thread_index_in_threadgroup]])                                      \
{                                                                                          \
    uint chunks = (p.cols + CHUNK - 1u) / CHUNK;                                           \
    uint r0 = group.x * p.group_rows;                                                      \
    uint nr = min(p.rows - r0, p.group_rows);                                              \
    uint token = group.y;                                                                  \
    device const float *xt = x + ulong(token / p.x_div) * p.cols;                          \
    ulong base = p.weight_offset                                                           \
        + (p.indirect != 0u ? ulong(picks[token]) * p.expert_stride : 0ul);                \
    for (uint unit = thread_id; unit < nr * chunks; unit += p.threads) {                   \
        uint r = unit / chunks;                                                            \
        uint chunk = unit - r * chunks;                                                    \
        device const uchar *row = weights + base + ulong(r0 + r) * p.row_bytes;            \
        float sum = 0.0f;                                                                  \
        for (uint c0 = chunk * CHUNK; c0 < min((chunk + 1u) * CHUNK, p.cols); c0 += 32u) { \
            float w[32];                                                                   \
            DEQ(row, c0, 32u, p.cols, w);                                                  \
            if (c0 + 32u <= p.cols) {                                                      \
                for (uint i = 0; i < 8u; i++) {                                            \
                    float4 v = float4(*(device const packed_float4 *)(xt + c0 + 4u * i));  \
                    sum = fma(w[4u * i], v.x, sum);                                        \
                    sum = fma(w[4u * i + 1u], v.y, sum);                                   \
                    sum = fma(w[4u * i + 2u], v.z, sum);                                   \
                    sum = fma(w[4u * i + 3u], v.w, sum);                                   \
                }                                                                          \
            } else {                                                                       \
                for (uint i = 0; i < 32u; i++) {                                           \
                    float v = c0 + i < p.cols ? xt[min(c0 + i, p.cols - 1u)] : 0.0f;       \
                    sum = fma(w[i], v, sum);                                               \
                }                                                                          \
            }                                                                              \
        }                                                                                  \
        part[unit] = sum;                                                                  \
    }                                                                                      \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                       \
    /* The backend gives a threadgroup no more rows than threads. */                       \
    uint r = thread_id;                                                                    \
    if (r < nr) {                                                                          \
        float acc = 0.0f;                                                                  \
        for (uint c = 0; c < chunks; c++) {                                                \
            acc += part[r * chunks + c];                                                   \
        }                                                                                  \
        if (p.has_bias != 0u) {                                                            \
            acc += vectors[p.bias_offset + r0 + r];                                        \
        }                                                                                  \
        y[ulong(token) * p.rows + r0 + r] = acc;                                           \
    }                                                                                      \
}

GEMV_KERNEL(fused_dequant_gemv_f32, deq_f32)
GEMV_KERNEL(fused_dequant_gemv_f16, deq_f16)
GEMV_KERNEL(fused_dequant_gemv_bf16, deq_bf16)
GEMV_KERNEL(fused_dequant_gemv_q4_0, deq_q4_0)
GEMV_KERNEL(fused_dequant_gemv_q5_0, deq_q5_0)
GEMV_KERNEL(fused_dequant_gemv_q8_0, deq_q8_0)
GEMV_KERNEL(fused_dequant_gemv_q4_k, deq_q4_k)
GEMV_KERNEL(fused_dequant_gemv_q5_k, deq_q5_k)
GEMV_KERNEL(fused_dequant_gemv_q6_k, deq_q6_k)
