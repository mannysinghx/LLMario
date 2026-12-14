// Weights from their stored formats, for the matrix kernels (fused_dequant_gemv and
// fused_dequant_gemm). The block layouts are ggml's; crates/engine-backend/src/dequant.rs is
// the reference decoder.

// The matrix kernels' parameters.
struct GemvParams {
    ulong weight_offset;  // bytes, into the weights buffer
    uint rows;
    uint cols;
    uint row_bytes;
    uint tokens;
    uint has_bias;
    uint bias_offset;     // in floats, into the vectors buffer
    uint group_rows;      // fused_dequant_gemv: rows of one threadgroup
    uint threads;         // fused_dequant_gemv: threads of one threadgroup
    // fused_dequant_gemv only. With `indirect`, output row t is computed with the matrix at
    // weight_offset + picks[t] * expert_stride (one expert of a 3-D tensor), from input row
    // t / x_div; otherwise x_div is 1 and picks is not read.
    ulong expert_stride;
    uint x_div;
    uint indirect;
};

// The matrix kernels take every sum in the same order, so that an output is the same, bit for
// bit, whichever of them computes it and whatever else is in the batch:
//
//   - a row is cut into chunks of CHUNK columns, from column 0;
//   - a chunk's sum starts at +0 and takes its columns in order, each with one fused
//     multiply-add: sum = fma(weight, x, sum);
//   - the chunks' sums are added in order, from +0, and the bias last.
//
// The kernels take a chunk's columns 32 at a time. A 32 that starts past the end of the row is
// left out; columns past the end inside one that starts before it count as zeros (a zero
// weight times a zero activation).
#define CHUNK 64

// Four bytes at any alignment as one word, the first byte lowest: tensors in a model file are
// not always aligned for their element type.
static inline uint ld_word(device const uchar *p) {
    return as_type<uint>(uchar4(*(device const packed_uchar4 *)p));
}

// A half float at any alignment, converted by the GPU, which the backend checks against the
// exact conversion for every half before it uses these kernels.
static inline float ld_half(device const uchar *p) {
    return float(as_type<half>(ushort(ld_u16(p))));
}

// The four bytes of `word`, each as scale * byte + bias in one rounding.
static inline void put4(uint word, float scale, float bias, thread float *w) {
    w[0] = fma(scale, float(word & 0xFFu), bias);
    w[1] = fma(scale, float((word >> 8) & 0xFFu), bias);
    w[2] = fma(scale, float((word >> 16) & 0xFFu), bias);
    w[3] = fma(scale, float(word >> 24), bias);
}

// Four bits to the lowest bit of four bytes: bit b goes to bit 8 * b.
static inline uint spread4(uint bits) {
    return (bits * 0x00204081u) & 0x01010101u;
}

// Each of these decodes n consecutive weights of a row into w, from column c0: n is 16 or 32,
// c0 a multiple of 16, and the n are inside one 32 that starts at a multiple of 32. The block
// formats' rows are whole blocks, so their weights are always inside the row; the plain
// formats give zeros past the end.
//
// Where the reference multiplies a shifted integer by a scale, (q - k) * d, these compute
// fma(d, q, -(k * d)): the same number, since k * d is exact and the sum is rounded once.

static inline void deq_f32(device const uchar *row, uint c0, uint n, uint cols, thread float *w) {
    for (uint i = 0; i < n; i++) {
        uint c = c0 + i;
        w[i] = c < cols ? ld_f32(row + 4u * min(c, cols - 1u)) : 0.0f;
    }
}

static inline void deq_f16(device const uchar *row, uint c0, uint n, uint cols, thread float *w) {
    for (uint i = 0; i < n; i++) {
        uint c = c0 + i;
        w[i] = c < cols ? ld_f16(row + 2u * min(c, cols - 1u)) : 0.0f;
    }
}

static inline void deq_bf16(device const uchar *row, uint c0, uint n, uint cols, thread float *w) {
    for (uint i = 0; i < n; i++) {
        uint c = c0 + i;
        w[i] = c < cols ? ld_bf16(row + 2u * min(c, cols - 1u)) : 0.0f;
    }
}

// Q4_0: d (half), 16 bytes of nibbles. Element j of a block is the low nibble of byte j,
// element j + 16 the high nibble; a weight is (nibble - 8) * d.
static inline void deq_q4_0(device const uchar *row, uint c0, uint n, uint cols, thread float *w) {
    device const uchar *blk = row + 18u * (c0 / 32u);
    float d = ld_half(blk);
    float bias = -(8.0f * d);
    for (uint h = 0; h < n / 16u; h++) {
        uint shift = (c0 % 32u) / 4u + 4u * h;
        for (uint i = 0; i < 4u; i++) {
            uint word = ld_word(blk + 2u + 4u * i);
            put4((word >> shift) & 0x0F0F0F0Fu, d, bias, w + 16u * h + 4u * i);
        }
    }
}

// Q5_0: d (half), 32 fifth bits (u32), 16 bytes of nibbles; a weight is (5-bit - 16) * d.
static inline void deq_q5_0(device const uchar *row, uint c0, uint n, uint cols, thread float *w) {
    device const uchar *blk = row + 22u * (c0 / 32u);
    float d = ld_half(blk);
    float bias = -(16.0f * d);
    uint fifth = ld_word(blk + 2);
    for (uint h = 0; h < n / 16u; h++) {
        // The first of these sixteen elements in the block: 0 or 16.
        uint e = c0 % 32u + 16u * h;
        for (uint i = 0; i < 4u; i++) {
            uint word = ld_word(blk + 6u + 4u * i);
            uint nibbles = (word >> (e / 4u)) & 0x0F0F0F0Fu;
            uint top = spread4((fifth >> (e + 4u * i)) & 0xFu) << 4;
            put4(nibbles | top, d, bias, w + 16u * h + 4u * i);
        }
    }
}

// Q8_0: d (half), 32 signed bytes; a weight is byte * d. A signed byte is the unsigned byte
// with its top bit flipped, less 128.
static inline void deq_q8_0(device const uchar *row, uint c0, uint n, uint cols, thread float *w) {
    device const uchar *blk = row + 34u * (c0 / 32u);
    float d = ld_half(blk);
    float bias = -(128.0f * d);
    device const uchar *q = blk + 2u + c0 % 32u;
    for (uint i = 0; i < n / 4u; i++) {
        put4(ld_word(q + 4u * i) ^ 0x80808080u, d, bias, w + 4u * i);
    }
}

// Q4_K: a super-block of 256 is d and dmin (halves), 12 bytes of 6-bit scales and minima, 128
// bytes of nibbles. Sub-block `sub` is 32 elements with their own scale and minimum; a weight
// is d * scale * nibble - dmin * minimum.
static inline void deq_q4_k(device const uchar *row, uint c0, uint n, uint cols, thread float *w) {
    device const uchar *blk = row + 144u * (c0 / 256u);
    uint within = c0 % 256u;
    uint sub = within / 32u;
    device const uchar *sc = blk + 4;
    uint scale;
    uint minimum;
    if (sub < 4u) {
        scale = sc[sub] & 63u;
        minimum = sc[sub + 4u] & 63u;
    } else {
        scale = (sc[sub + 4u] & 0xFu) | ((uint(sc[sub - 4u]) >> 6) << 4);
        minimum = (uint(sc[sub + 4u]) >> 4) | ((uint(sc[sub]) >> 6) << 4);
    }
    device const uchar *q = blk + 16u + (sub / 2u) * 32u + within % 32u;
    uint shift = 4u * (sub % 2u);
    float dl = ld_half(blk) * float(scale);
    float bias = -(ld_half(blk + 2) * float(minimum));
    for (uint i = 0; i < n / 4u; i++) {
        put4((ld_word(q + 4u * i) >> shift) & 0x0F0F0F0Fu, dl, bias, w + 4u * i);
    }
}

// Q5_K: Q4_K's layout with 32 bytes of fifth bits between the scales and the nibbles: d and
// dmin (halves), 12 bytes of scales and minima, qh[32], qs[128]. The fifth bit of element l of
// sub-block `sub` is bit `sub` of qh[l]; a weight is d * scale * (nibble + 16 * bit) - dmin *
// minimum. The product is exact (a half times a 6-bit scale times a 5-bit code), so one fma
// rounds as the reference's product and difference do.
static inline void deq_q5_k(device const uchar *row, uint c0, uint n, uint cols, thread float *w) {
    device const uchar *blk = row + 176u * (c0 / 256u);
    uint within = c0 % 256u;
    uint sub = within / 32u;
    device const uchar *sc = blk + 4;
    uint scale;
    uint minimum;
    if (sub < 4u) {
        scale = sc[sub] & 63u;
        minimum = sc[sub + 4u] & 63u;
    } else {
        scale = (sc[sub + 4u] & 0xFu) | ((uint(sc[sub - 4u]) >> 6) << 4);
        minimum = (uint(sc[sub + 4u]) >> 4) | ((uint(sc[sub]) >> 6) << 4);
    }
    device const uchar *qh = blk + 16u + within % 32u;
    device const uchar *q = blk + 48u + (sub / 2u) * 32u + within % 32u;
    uint shift = 4u * (sub % 2u);
    float dl = ld_half(blk) * float(scale);
    float bias = -(ld_half(blk + 2) * float(minimum));
    for (uint i = 0; i < n / 4u; i++) {
        uint low = (ld_word(q + 4u * i) >> shift) & 0x0F0F0F0Fu;
        uint high = ((ld_word(qh + 4u * i) >> sub) & 0x01010101u) << 4;
        put4(low | high, dl, bias, w + 4u * i);
    }
}

// Q6_K: a super-block of 256 is 128 bytes of low nibbles, 64 bytes of high pairs, 16 signed
// scales and d (half). It is two halves of 128 elements, each four quarters of 32; sixteen
// elements share a scale; a weight is d * scale * (6-bit - 32).
static inline void deq_q6_k(device const uchar *row, uint c0, uint n, uint cols, thread float *w) {
    device const uchar *blk = row + 210u * (c0 / 256u);
    uint within = c0 % 256u;
    uint half_block = within / 128u;
    uint quarter = (within % 128u) / 32u;
    uint l0 = within % 32u;
    device const uchar *ql = blk + half_block * 64u + (quarter % 2u) * 32u + l0;
    device const uchar *qh = blk + 128u + half_block * 32u + l0;
    uint nibble_shift = quarter >= 2u ? 4u : 0u;
    uint pair_shift = 2u * quarter;
    device const uchar *sc = blk + 192u + half_block * 8u + 2u * quarter + l0 / 16u;
    float d = ld_half(blk + 208);
    for (uint h = 0; h < n / 16u; h++) {
        float dl = d * float(as_type<char>(sc[h]));
        float bias = -(32.0f * dl);
        for (uint i = 4u * h; i < 4u * h + 4u; i++) {
            uint low = (ld_word(ql + 4u * i) >> nibble_shift) & 0x0F0F0F0Fu;
            uint high = (ld_word(qh + 4u * i) >> pair_shift) & 0x03030303u;
            put4(low | (high << 4), dl, bias, w + 4u * i);
        }
    }
}
