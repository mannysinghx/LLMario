// Weights from their stored formats, for the matrix kernels (fused_dequant_gemv and
// fused_dequant_gemm). The block layouts are ggml's; crates/engine-backend/src/dequant.rs is
// the reference decoder, and a weight decoded here is the float it decodes, bit for bit.
//
// The including kernel declares the matrix as `uint w[]`, starting at the buffer's first byte,
// and includes common.glsl first. The backend gives the buffer eight bytes more than the
// matrix, so a word may be loaded from any byte of it.

// The matrix kernels take every sum in the same order, so that an output is the same, bit for
// bit, whichever of them computes it and whatever else is in the batch:
//
//   - a row is cut into chunks of CHUNK columns, from column 0;
//   - a chunk's sum starts at +0 and takes its columns in order, a column a step (`mac`
//     below);
//   - the chunks' sums are added in order, from +0, and the bias last.
//
// The kernels take a chunk's columns 32 at a time. A 32 that starts past the end of the row is
// left out; columns past the end inside one that starts before it count as zeros (a zero
// weight times a zero activation).
#define CHUNK 64u

// Whether a step of a sum is one fused multiply-add. The backend sets it when it builds a
// kernel: true only if the device's fma() gave the correctly rounded result for every case of
// fma_selftest.comp, on floats and on vectors, when the backend started.
layout(constant_id = 2) const bool FUSED = false;

// One step of a sum: sum + wgt * v. Either one fused multiply-add, or the product and the sum
// each rounded. Which of the two is the same in every matrix kernel, and neither is left to
// the driver: fma() may be a product and a sum on a device (hence the check), and an
// expression that is not `precise` may be fused in one kernel and not in the other.
float mac(float sum, float wgt, float v) {
    precise float r;
    if (FUSED) {
        r = fma(wgt, v, sum);
    } else {
        r = sum + wgt * v;
    }
    return r;
}

vec4 mac(vec4 sum, vec4 wgt, vec4 v) {
    precise vec4 r;
    if (FUSED) {
        r = fma(wgt, v, sum);
    } else {
        r = sum + wgt * v;
    }
    return r;
}

// The weights a decoder was last asked for.
float W[32];

uint ld_u8(uint b) {
    return (w[b >> 2] >> ((b & 3u) << 3)) & 0xFFu;
}

int ld_i8(uint b) {
    int v = int(ld_u8(b));
    return v >= 128 ? v - 256 : v;
}

// Four bytes from any byte offset as one word, the first byte lowest: tensors in a model file
// are not always aligned for their element type. (When the offset is a multiple of 4 the
// second word is shifted out whole.)
uint ld_word(uint b) {
    uint i = b >> 2;
    uint s = (b & 3u) << 3;
    return (w[i] >> s) | ((w[i + 1u] << 1) << (31u - s));
}

// The 16 bits at an even byte offset. Every row, block and half float of a matrix starts at
// one: rows and blocks are an even number of bytes.
uint ld_u16(uint b) {
    return (w[b >> 2] >> ((b & 2u) << 3)) & 0xFFFFu;
}

float ld_half(uint b) {
    return half_to_float(ld_u16(b));
}

// The four bytes of `word`, each as scale * (byte - k), into W from `at`: the reference's
// (q - k) as f32 * d.
void put4(uint word, int k, float scale, uint at) {
    ivec4 q = ivec4((uvec4(word) >> uvec4(0u, 8u, 16u, 24u)) & 0xFFu) - k;
    precise vec4 t = scale * vec4(q);
    W[at] = t.x;
    W[at + 1u] = t.y;
    W[at + 2u] = t.z;
    W[at + 3u] = t.w;
}

// As put4, for Q4_K: each byte as scale * byte - minimum, the product and the difference each
// rounded, as in the reference.
void put4_min(uint word, float scale, float minimum, uint at) {
    vec4 q = vec4((uvec4(word) >> uvec4(0u, 8u, 16u, 24u)) & 0xFFu);
    precise vec4 t = scale * q - minimum;
    W[at] = t.x;
    W[at + 1u] = t.y;
    W[at + 2u] = t.z;
    W[at + 3u] = t.w;
}

// Four bits to the lowest bit of four bytes: bit b goes to bit 8 * b.
uint spread4(uint bits) {
    return (bits * 0x00204081u) & 0x01010101u;
}

// Each of these decodes n consecutive weights of the row at byte `row` into W, from column c0:
// n is 16 or 32, c0 a multiple of 16, and the n are inside one 32 that starts at a multiple of
// 32. The block formats' rows are whole blocks, so their weights are always inside the row;
// the plain formats give zeros past the end.

void deq_f32(uint row, uint c0, uint n, uint cols) {
    for (uint i = 0u; i < n; i++) {
        uint c = c0 + i;
        W[i] = c < cols ? uintBitsToFloat(w[(row >> 2) + min(c, cols - 1u)]) : 0.0;
    }
}

void deq_f16(uint row, uint c0, uint n, uint cols) {
    for (uint i = 0u; i < n; i++) {
        uint c = c0 + i;
        W[i] = c < cols ? ld_half(row + 2u * min(c, cols - 1u)) : 0.0;
    }
}

void deq_bf16(uint row, uint c0, uint n, uint cols) {
    for (uint i = 0u; i < n; i++) {
        uint c = c0 + i;
        W[i] = c < cols ? uintBitsToFloat(ld_u16(row + 2u * min(c, cols - 1u)) << 16) : 0.0;
    }
}

// Q4_0: d (half), 16 bytes of nibbles. Element j of a block is the low nibble of byte j,
// element j + 16 the high nibble; a weight is (nibble - 8) * d.
void deq_q4_0(uint row, uint c0, uint n, uint cols) {
    uint blk = row + 18u * (c0 / 32u);
    float d = ld_half(blk);
    for (uint h = 0u; h < n / 16u; h++) {
        uint shift = (c0 % 32u) / 4u + 4u * h;
        for (uint i = 0u; i < 4u; i++) {
            uint word = ld_word(blk + 2u + 4u * i);
            put4((word >> shift) & 0x0F0F0F0Fu, 8, d, 16u * h + 4u * i);
        }
    }
}

// Q5_0: d (half), 32 fifth bits (u32), 16 bytes of nibbles; a weight is (5-bit - 16) * d.
void deq_q5_0(uint row, uint c0, uint n, uint cols) {
    uint blk = row + 22u * (c0 / 32u);
    float d = ld_half(blk);
    uint fifth = ld_word(blk + 2u);
    for (uint h = 0u; h < n / 16u; h++) {
        // The first of these sixteen elements in the block: 0 or 16.
        uint e = c0 % 32u + 16u * h;
        for (uint i = 0u; i < 4u; i++) {
            uint word = ld_word(blk + 6u + 4u * i);
            uint nibbles = (word >> (e / 4u)) & 0x0F0F0F0Fu;
            uint top = spread4((fifth >> (e + 4u * i)) & 0xFu) << 4;
            put4(nibbles | top, 16, d, 16u * h + 4u * i);
        }
    }
}

// Q8_0: d (half), 32 signed bytes; a weight is byte * d. A signed byte is the unsigned byte
// with its top bit flipped, less 128.
void deq_q8_0(uint row, uint c0, uint n, uint cols) {
    uint blk = row + 34u * (c0 / 32u);
    float d = ld_half(blk);
    uint q = blk + 2u + c0 % 32u;
    for (uint i = 0u; i < n / 4u; i++) {
        put4(ld_word(q + 4u * i) ^ 0x80808080u, 128, d, 4u * i);
    }
}

// Q4_K: a super-block of 256 is d and dmin (halves), 12 bytes of 6-bit scales and minima, 128
// bytes of nibbles. Sub-block `sub` is 32 elements with their own scale and minimum; a weight
// is d * scale * nibble - dmin * minimum.
void deq_q4_k(uint row, uint c0, uint n, uint cols) {
    uint blk = row + 144u * (c0 / 256u);
    uint within = c0 % 256u;
    uint sub = within / 32u;
    uint sc = blk + 4u;
    uint scale;
    uint minimum;
    if (sub < 4u) {
        scale = ld_u8(sc + sub) & 63u;
        minimum = ld_u8(sc + sub + 4u) & 63u;
    } else {
        scale = (ld_u8(sc + sub + 4u) & 0xFu) | ((ld_u8(sc + sub - 4u) >> 6) << 4);
        minimum = (ld_u8(sc + sub + 4u) >> 4) | ((ld_u8(sc + sub) >> 6) << 4);
    }
    uint q = blk + 16u + (sub / 2u) * 32u + within % 32u;
    uint shift = 4u * (sub % 2u);
    // `precise`: each product is rounded on its own, as in the reference.
    precise float dl = ld_half(blk) * float(scale);
    precise float ml = ld_half(blk + 2u) * float(minimum);
    for (uint i = 0u; i < n / 4u; i++) {
        put4_min((ld_word(q + 4u * i) >> shift) & 0x0F0F0F0Fu, dl, ml, 4u * i);
    }
}

// Q6_K: a super-block of 256 is 128 bytes of low nibbles, 64 bytes of high pairs, 16 signed
// scales and d (half). It is two halves of 128 elements, each four quarters of 32; sixteen
// elements share a scale; a weight is d * scale * (6-bit - 32).
void deq_q6_k(uint row, uint c0, uint n, uint cols) {
    uint blk = row + 210u * (c0 / 256u);
    uint within = c0 % 256u;
    uint half_block = within / 128u;
    uint quarter = (within % 128u) / 32u;
    uint l0 = within % 32u;
    uint ql = blk + half_block * 64u + (quarter % 2u) * 32u + l0;
    uint qh = blk + 128u + half_block * 32u + l0;
    uint nibble_shift = quarter >= 2u ? 4u : 0u;
    uint pair_shift = 2u * quarter;
    uint sc = blk + 192u + half_block * 8u + 2u * quarter + l0 / 16u;
    float d = ld_half(blk + 208u);
    for (uint h = 0u; h < n / 16u; h++) {
        precise float dl = d * float(ld_i8(sc + h));
        for (uint i = 4u * h; i < 4u * h + 4u; i++) {
            uint low = (ld_word(ql + 4u * i) >> nibble_shift) & 0x0F0F0F0Fu;
            uint high = (ld_word(qh + 4u * i) >> pair_shift) & 0x03030303u;
            put4(low | (high << 4), 32, dl, 4u * i);
        }
    }
}
