// fused_dequant_gemv: `y[t][r] = (row r of W) . x[t] (+ bias[r])`, decoding W from its stored
// format on the fly. One kernel per format; one thread per output element.
//
// The block layouts are ggml's; crates/engine-backend/src/dequant.rs is the reference decoder.
// Where a block has a common scale, the kernel sums `quant * x` and scales once, which is the
// same number up to rounding.

struct GemvParams {
    ulong weight_offset;  // bytes, into the weights buffer
    uint rows;
    uint cols;
    uint row_bytes;
    uint tokens;
    uint has_bias;
    uint bias_offset;     // in floats, into the vectors buffer
};

static float dot_f32(device const uchar *w, device const float *x, uint n) {
    float s = 0.0f;
    for (uint i = 0; i < n; i++) {
        s += ld_f32(w + 4u * i) * x[i];
    }
    return s;
}

static float dot_f16(device const uchar *w, device const float *x, uint n) {
    float s = 0.0f;
    for (uint i = 0; i < n; i++) {
        s += ld_f16(w + 2u * i) * x[i];
    }
    return s;
}

static float dot_bf16(device const uchar *w, device const float *x, uint n) {
    float s = 0.0f;
    for (uint i = 0; i < n; i++) {
        s += ld_bf16(w + 2u * i) * x[i];
    }
    return s;
}

// Q4_0: d (half), 16 bytes of nibbles. Element j is the low nibble of byte j, element j + 16
// the high nibble; value = (nibble - 8) * d.
static float dot_q4_0(device const uchar *w, device const float *x, uint n) {
    float s = 0.0f;
    for (uint b = 0; b < n / 32u; b++, w += 18, x += 32) {
        float part = 0.0f;
        for (uint j = 0; j < 16u; j++) {
            uint q = w[2u + j];
            part += float(int(q & 0xFu) - 8) * x[j];
            part += float(int(q >> 4) - 8) * x[j + 16u];
        }
        s += part * ld_f16(w);
    }
    return s;
}

// Q5_0: d (half), 32 fifth bits (u32), 16 bytes of nibbles; value = (5-bit - 16) * d.
static float dot_q5_0(device const uchar *w, device const float *x, uint n) {
    float s = 0.0f;
    for (uint b = 0; b < n / 32u; b++, w += 22, x += 32) {
        uint qh = ld_u32(w + 2);
        float part = 0.0f;
        for (uint j = 0; j < 16u; j++) {
            uint q = w[6u + j];
            uint x0 = (q & 0xFu) | (((qh >> j) << 4) & 0x10u);
            uint x1 = (q >> 4) | ((qh >> (j + 12u)) & 0x10u);
            part += float(int(x0) - 16) * x[j];
            part += float(int(x1) - 16) * x[j + 16u];
        }
        s += part * ld_f16(w);
    }
    return s;
}

// Q8_0: d (half), 32 signed bytes; value = byte * d.
static float dot_q8_0(device const uchar *w, device const float *x, uint n) {
    float s = 0.0f;
    for (uint b = 0; b < n / 32u; b++, w += 34, x += 32) {
        float part = 0.0f;
        for (uint j = 0; j < 32u; j++) {
            part += float(as_type<char>(w[2u + j])) * x[j];
        }
        s += part * ld_f16(w);
    }
    return s;
}

// Q4_K: d, dmin (halves), 12 bytes holding eight 6-bit (scale, min) pairs, 128 bytes of
// nibbles. Sub-block s (32 elements) = d * scale_s * nibble - dmin * min_s.
static float dot_q4_k(device const uchar *w, device const float *x, uint n) {
    float s = 0.0f;
    for (uint b = 0; b < n / 256u; b++, w += 144, x += 256) {
        float d = ld_f16(w);
        float dmin = ld_f16(w + 2);
        device const uchar *sc = w + 4;
        device const uchar *qs = w + 16;
        for (uint sub = 0; sub < 8u; sub++) {
            uint scale;
            uint minimum;
            if (sub < 4u) {
                scale = sc[sub] & 63u;
                minimum = sc[sub + 4u] & 63u;
            } else {
                scale = (sc[sub + 4u] & 0xFu) | ((uint(sc[sub - 4u]) >> 6) << 4);
                minimum = (uint(sc[sub + 4u]) >> 4) | ((uint(sc[sub]) >> 6) << 4);
            }
            device const uchar *q = qs + (sub / 2u) * 32u;
            uint shift = 4u * (sub % 2u);
            device const float *xs = x + sub * 32u;
            float dot = 0.0f;
            float sum = 0.0f;
            for (uint l = 0; l < 32u; l++) {
                dot += float((uint(q[l]) >> shift) & 0xFu) * xs[l];
                sum += xs[l];
            }
            s += d * float(scale) * dot - dmin * float(minimum) * sum;
        }
    }
    return s;
}

// Q6_K: 128 bytes of low nibbles, 64 bytes of high bit pairs, 16 signed scales, d (half).
// Sixteen elements share a scale; value = d * scale * (6-bit - 32).
static float dot_q6_k(device const uchar *w, device const float *x, uint n) {
    float s = 0.0f;
    for (uint b = 0; b < n / 256u; b++, w += 210, x += 256) {
        device const uchar *sc = w + 192;
        float d = ld_f16(w + 208);
        float part = 0.0f;
        for (uint h = 0; h < 2u; h++) {
            device const uchar *ql = w + h * 64u;
            device const uchar *qh = w + 128u + h * 32u;
            device const float *xs = x + h * 128u;
            for (uint is = 0; is < 2u; is++) {
                float a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
                for (uint l = is * 16u; l < is * 16u + 16u; l++) {
                    uint lo0 = ql[l];
                    uint lo1 = ql[l + 32u];
                    uint hi = qh[l];
                    a1 += float(int((lo0 & 0xFu) | ((hi & 3u) << 4)) - 32) * xs[l];
                    a2 += float(int((lo1 & 0xFu) | (((hi >> 2) & 3u) << 4)) - 32) * xs[l + 32u];
                    a3 += float(int((lo0 >> 4) | (((hi >> 4) & 3u) << 4)) - 32) * xs[l + 64u];
                    a4 += float(int((lo1 >> 4) | (((hi >> 6) & 3u) << 4)) - 32) * xs[l + 96u];
                }
                device const uchar *scales = sc + h * 8u + is;
                part += float(as_type<char>(scales[0])) * a1;
                part += float(as_type<char>(scales[2])) * a2;
                part += float(as_type<char>(scales[4])) * a3;
                part += float(as_type<char>(scales[6])) * a4;
            }
        }
        s += d * part;
    }
    return s;
}

#define GEMV_KERNEL(NAME, DOT)                                                      \
kernel void NAME(                                                                   \
    constant GemvParams &p [[buffer(0)]],                                           \
    device const uchar *weights [[buffer(1)]],                                      \
    device const float *x [[buffer(2)]],                                            \
    device float *y [[buffer(3)]],                                                  \
    device const float *vectors [[buffer(4)]],                                      \
    uint2 id [[thread_position_in_grid]])                                           \
{                                                                                   \
    if (id.x >= p.rows || id.y >= p.tokens) {                                       \
        return;                                                                     \
    }                                                                               \
    device const uchar *row = weights + p.weight_offset + ulong(id.x) * p.row_bytes; \
    float acc = DOT(row, x + ulong(id.y) * p.cols, p.cols);                         \
    if (p.has_bias != 0u) {                                                         \
        acc += vectors[p.bias_offset + id.x];                                       \
    }                                                                               \
    y[ulong(id.y) * p.rows + id.x] = acc;                                           \
}

GEMV_KERNEL(fused_dequant_gemv_f32, dot_f32)
GEMV_KERNEL(fused_dequant_gemv_f16, dot_f16)
GEMV_KERNEL(fused_dequant_gemv_bf16, dot_bf16)
GEMV_KERNEL(fused_dequant_gemv_q4_0, dot_q4_0)
GEMV_KERNEL(fused_dequant_gemv_q5_0, dot_q5_0)
GEMV_KERNEL(fused_dequant_gemv_q8_0, dot_q8_0)
GEMV_KERNEL(fused_dequant_gemv_q4_k, dot_q4_k)
GEMV_KERNEL(fused_dequant_gemv_q6_k, dot_q6_k)
