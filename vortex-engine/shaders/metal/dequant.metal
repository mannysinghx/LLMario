// Weights from their stored formats, for the matrix kernels (fused_dequant_gemv and
// fused_dequant_gemm). The block layouts are ggml's; each weight is decoded to exactly the
// value the reference decoder gives it (crates/engine-backend/src/dequant.rs).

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
    uint width;           // fused_dequant_gemv: threads of one threadgroup
};

// The matrix kernels take every sum in the same order, so that an output is the same, bit for
// bit, whichever of them computes it and whatever else is in the batch:
//
//   - a row is cut into spans of SPAN columns, from column 0;
//   - a span's sum starts at +0 and takes its columns in order, each with one fused
//     multiply-add: sum = fma(weight, x, sum);
//   - the spans' sums are added in order, from +0, and the bias last.
//
// Columns past the end of a row count as zeros, which change no sum.
#define SPAN 32

// Sixteen consecutive weights of a row, from column c0 (a multiple of 16), into v. The
// quantised formats' rows are whole blocks, so their sixteen are always inside the row; the
// plain formats check each column.

static inline void deq16_f32(device const uchar *row, uint c0, uint cols, thread float *v) {
    for (uint i = 0; i < 16u; i++) {
        v[i] = c0 + i < cols ? ld_f32(row + 4u * (c0 + i)) : 0.0f;
    }
}

static inline void deq16_f16(device const uchar *row, uint c0, uint cols, thread float *v) {
    for (uint i = 0; i < 16u; i++) {
        v[i] = c0 + i < cols ? ld_f16(row + 2u * (c0 + i)) : 0.0f;
    }
}

static inline void deq16_bf16(device const uchar *row, uint c0, uint cols, thread float *v) {
    for (uint i = 0; i < 16u; i++) {
        v[i] = c0 + i < cols ? ld_bf16(row + 2u * (c0 + i)) : 0.0f;
    }
}

// Q4_0: element j of a block is the low nibble of byte j, element j + 16 the high nibble.
static inline void deq16_q4_0(device const uchar *row, uint c0, uint cols, thread float *v) {
    device const uchar *blk = row + 18u * (c0 / 32u);
    uint shift = 4u * ((c0 % 32u) / 16u);
    float d = ld_f16(blk);
    for (uint j = 0; j < 16u; j++) {
        v[j] = float(int((uint(blk[2u + j]) >> shift) & 0xFu) - 8) * d;
    }
}

static inline void deq16_q5_0(device const uchar *row, uint c0, uint cols, thread float *v) {
    device const uchar *blk = row + 22u * (c0 / 32u);
    bool high = (c0 % 32u) != 0u;
    float d = ld_f16(blk);
    uint qh = ld_u32(blk + 2);
    for (uint j = 0; j < 16u; j++) {
        uint q = blk[6u + j];
        uint value = high ? ((q >> 4) | ((qh >> (j + 12u)) & 0x10u))
                          : ((q & 0xFu) | (((qh >> j) << 4) & 0x10u));
        v[j] = float(int(value) - 16) * d;
    }
}

static inline void deq16_q8_0(device const uchar *row, uint c0, uint cols, thread float *v) {
    device const uchar *blk = row + 34u * (c0 / 32u);
    float d = ld_f16(blk);
    device const uchar *q = blk + 2u + (c0 % 32u);
    for (uint j = 0; j < 16u; j++) {
        v[j] = float(as_type<char>(q[j])) * d;
    }
}

// Q4_K: sub-block `sub` of a super-block is 32 elements with their own 6-bit scale and minimum.
static inline void deq16_q4_k(device const uchar *row, uint c0, uint cols, thread float *v) {
    device const uchar *w = row + 144u * (c0 / 256u);
    uint within = c0 % 256u;
    uint sub = within / 32u;
    float d = ld_f16(w);
    float dmin = ld_f16(w + 2);
    device const uchar *sc = w + 4;
    uint scale;
    uint minimum;
    if (sub < 4u) {
        scale = sc[sub] & 63u;
        minimum = sc[sub + 4u] & 63u;
    } else {
        scale = (sc[sub + 4u] & 0xFu) | ((uint(sc[sub - 4u]) >> 6) << 4);
        minimum = (uint(sc[sub + 4u]) >> 4) | ((uint(sc[sub]) >> 6) << 4);
    }
    device const uchar *q = w + 16u + (sub / 2u) * 32u + (within % 32u);
    uint shift = 4u * (sub % 2u);
    float dl = d * float(scale);
    float ml = dmin * float(minimum);
    for (uint j = 0; j < 16u; j++) {
        v[j] = dl * float((uint(q[j]) >> shift) & 0xFu) - ml;
    }
}

// Q6_K: a super-block is two halves of 128 elements, each four quarters of 32; sixteen
// elements share a scale.
static inline void deq16_q6_k(device const uchar *row, uint c0, uint cols, thread float *v) {
    device const uchar *w = row + 210u * (c0 / 256u);
    uint within = c0 % 256u;
    uint h = within / 128u;
    uint quarter = (within % 128u) / 32u;
    uint l0 = within % 32u;
    device const uchar *ql = w + h * 64u + (quarter % 2u) * 32u + l0;
    device const uchar *qh = w + 128u + h * 32u + l0;
    float scale = float(as_type<char>(w[192u + h * 8u + l0 / 16u + 2u * quarter]));
    float dl = ld_f16(w + 208) * scale;
    uint nibble_shift = quarter >= 2u ? 4u : 0u;
    uint pair_shift = 2u * quarter;
    for (uint j = 0; j < 16u; j++) {
        uint low = (uint(ql[j]) >> nibble_shift) & 0xFu;
        uint high = (uint(qh[j]) >> pair_shift) & 3u;
        v[j] = dl * float(int(low | (high << 4)) - 32);
    }
}

