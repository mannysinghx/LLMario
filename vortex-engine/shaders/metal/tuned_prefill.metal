// Stage 8B.5. Stage one 8-element weight fragment per thread.
// One 32-wide K step feeds a 64 x 64 output tile. No half conversion of
// activations, dequantized weights or accumulators.
static inline void stage_weight(threadgroup float *w, thread const float *v, uint tid) {
    uint row = tid / 2;
    uint i = (tid % 2) * 1024 + row * 8;
    for (uint j = 0; j < 8; ++j) {
        w[i + j] = v[j];
        w[i + 512 + j] = v[j + 8];
    }
}

// Each lane stages eight columns. Both tile sizes use the same
// K-major 8x8 layout and preserve FP32 weights and activations.
template<uint Side>
static inline void stage_q8(constant GemvParams &p, device const uchar *weights,
    device const float *x, threadgroup float *w, threadgroup float *a,
    uint r, uint t, uint k, uint tid) {
    float4 lo = 0.0f, hi = 0.0f;
    uint c = (tid % 4) * 8;
    if (r < p.rows) {
        device const uchar *blk = weights + p.weight_offset + ulong(r) * p.row_bytes + (k / 32) * 34;
        float scale = ld_half(blk);
        lo = float4(as_type<char4>(ld_word(blk + 2 + c))) * scale;
        hi = float4(as_type<char4>(ld_word(blk + 6 + c))) * scale;
    }
    // Fetch activations alongside weights before waiting for the previous tile.
    ulong xi = ulong(min(t, p.tokens - 1)) * p.cols + k + c;
    float4 x0 = *(device const packed_float4 *)(x + xi);
    float4 x1 = *(device const packed_float4 *)(x + xi + 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint wi = (tid % 4) * (Side * 8) + (tid / 32) * 64 + (tid / 4) % 8;
    for (uint j = 0; j < 4; ++j) {
        w[wi + j * 8] = lo[j];
        w[wi + j * 8 + 32] = hi[j];
    }
    uint ai = (tid % 4) * (Side * 8) + (tid / 4) * 8;
    *(threadgroup packed_float4 *)(a + ai) = x0;
    *(threadgroup packed_float4 *)(a + ai + 4) = x1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void wide_q8(
    constant GemvParams &p [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    device const float *vectors [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float w[2048], a[2048];
    uint r0 = tile.x * 64, t0 = tile.y * 64;
    uint r = r0 + tid / 4, t = t0 + tid / 4;
    uint rr = (sg % 2) * 32, tt = (sg / 2) * 16;
    simdgroup_float8x8 acc[8];
    for (uint j = 0; j < 8; ++j) acc[j] = make_filled_simdgroup_matrix<float,8>(0.0f);
    for (uint k = 0; k < p.cols; k += 32) {
        stage_q8<64>(p, weights, x, w, a, r, t, k, tid);
        for (uint i = 0; i < 4; ++i) {
            simdgroup_float8x8 lhs[2], rhs[4];
            for (uint j = 0; j < 2; ++j) simdgroup_load(lhs[j], a + i * 512 + tt * 8 + j * 64, 8);
            for (uint j = 0; j < 4; ++j) simdgroup_load(rhs[j], w + i * 512 + rr * 8 + j * 64, 8);
            for (uint j = 0; j < 8; ++j)
                simdgroup_multiply_accumulate(acc[j], lhs[j / 4], rhs[j % 4], acc[j]);
        }
    }
    if (!p.has_bias && r0 + 64 <= p.rows && t0 + 64 <= p.tokens) {
        for (uint j = 0; j < 8; ++j)
            simdgroup_store(acc[j], y + ulong(t0 + tt + (j / 4) * 8) * p.rows + r0 + rr + (j % 4) * 8, p.rows);
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 8; ++j)
        simdgroup_store(acc[j], (tt < 32 ? w : a) + (tt % 32 + (j / 4) * 8) * 64 + rr + (j % 4) * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 4096; i += 256) {
        uint row = r0 + i % 64, token = t0 + i / 64;
        if (row < p.rows && token < p.tokens) {
            float value = i < 2048 ? w[i] : a[i - 2048];
            if (p.has_bias) value += vectors[p.bias_offset + row];
            y[ulong(token) * p.rows + row] = value;
        }
    }
}

// Stage 8B.11. Large bias-free Q8 matrices with complete 32-row tiles.
// Each of 128 threads stages eight weights and two eight-value activation
// fragments 32 tokens apart. Each SIMD group computes 16 tokens x 32 rows.
template<typename Params>
static inline void large_q8_tile(
    constant Params &p, device const uchar *weights, device const float *x,
    device float *y, uint width, uint r0, uint2 tile, uint tid, ushort sg,
    threadgroup float *w, threadgroup float *a)
{
    uint t0 = tile.y * 64;
    uint r = tile.x * 32 + tid / 4, t = t0 + tid / 4;
    uint tt = sg * 16;
    simdgroup_float8x8 acc[8];
    for (uint j = 0; j < 8; ++j) acc[j] = make_filled_simdgroup_matrix<float,8>(0.0f);
    device const uchar *row = weights + p.weight_offset + ulong(r) * p.row_bytes;
    uint c = (tid % 4) * 8;
    device const float *first = x + ulong(min(t, p.tokens - 1)) * p.cols + c;
    device const float *second = x + ulong(min(t + 32, p.tokens - 1)) * p.cols + c;
    for (uint k = 0; k < p.cols; k += 32) {
        device const uchar *blk = row + (k / 32) * 34;
        float scale = ld_half(blk);
        float4 v[2], u[4];
        for (uint j = 0; j < 2; ++j)
            v[j] = float4(as_type<char4>(ld_word(blk + 2 + c + j * 4))) * scale;
        for (uint j = 0; j < 2; ++j) {
            u[j] = *(device const packed_float4 *)(first + k + j * 4);
            u[j + 2] = *(device const packed_float4 *)(second + k + j * 4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint wi = (tid % 4) * 256 + (tid / 32) * 64 + (tid / 4) % 8;
        for (uint j = 0; j < 8; ++j)
            w[wi + j * 8] = v[j / 4][j % 4];
        uint ai = (tid % 4) * 512 + (tid / 4) * 8;
        for (uint j = 0; j < 4; ++j)
            *(threadgroup packed_float4 *)(a + ai + (j / 2) * 256 + (j % 2) * 4) = u[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 4; ++i) {
            simdgroup_float8x8 lhs[2], rhs[4];
            for (uint j = 0; j < 2; ++j) simdgroup_load(lhs[j], a + i * 512 + tt * 8 + j * 64, 8);
            for (uint j = 0; j < 4; ++j) simdgroup_load(rhs[j], w + i * 256 + j * 64, 8);
            for (uint j = 0; j < 8; ++j)
                simdgroup_multiply_accumulate(acc[j], lhs[j / 4], rhs[j % 4], acc[j]);
        }
    }
    // All four groups must finish reading a before any group reuses
    // its slice for the last, incomplete 16-token store.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t0 + tt + 16 <= p.tokens) {
        for (uint j = 0; j < 8; ++j)
            simdgroup_store(acc[j], y + ulong(t0 + tt + (j / 4) * 8) * width + r0 + (j % 4) * 8, width);
        return;
    }
    if (t0 + tt >= p.tokens) return;
    threadgroup float *scratch = a + sg * 512;
    for (uint j = 0; j < 8; ++j)
        simdgroup_store(acc[j], scratch + (j / 4) * 256 + (j % 4) * 8, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 16; ++i) {
        uint row = r0 + tid % 32, token = t0 + tt + i;
        if (token < p.tokens) y[ulong(token) * width + row] = scratch[i * 32 + tid % 32];
    }
}

kernel void large_q8(
    constant GemvParams &p [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    device const float *vectors [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float w[1024], a[2048];
    large_q8_tile(p, weights, x, y, p.rows, tile.x * 32, tile, tid, sg, w, a);
}

// Stage 8B.14. Each weight tile belongs entirely to QKV or to the gate.
// Keep the original weight row, but write to the final token stride and
// local feature offset. This avoids materializing and rereading joined.
struct SplitQ8Params {
    ulong weight_offset;
    uint cols, row_bytes, tokens, first, second, _pad;
};

kernel void split_q8(
    constant SplitQ8Params &p [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *qkv [[buffer(3)]],
    device float *gate [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float w[1024], a[2048];
    uint row = tile.x * 32;
    bool second = row >= p.first;
    large_q8_tile(p, weights, x, second ? gate : qkv, second ? p.second : p.first,
                  second ? row - p.first : row, tile, tid, sg, w, a);
}

// Stage 8B.9. For narrow, deep projections a 32x32 output tile
// exposes more independent groups and reduces unused output rows.
// Four 32-lane SIMD groups each own one 16x16 quadrant.
kernel void narrow_q8(
    constant GemvParams &p [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    device const float *vectors [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float w[1024], a[1024];
    uint r0 = tile.x * 32, t0 = tile.y * 32;
    uint r = r0 + tid / 4, t = t0 + tid / 4;
    uint rr = (sg % 2) * 16, tt = (sg / 2) * 16;
    simdgroup_float8x8 acc[4];
    for (uint j = 0; j < 4; ++j) acc[j] = make_filled_simdgroup_matrix<float,8>(0.0f);
    for (uint k = 0; k < p.cols; k += 32) {
        stage_q8<32>(p, weights, x, w, a, r, t, k, tid);
        for (uint i = 0; i < 4; ++i) {
            simdgroup_float8x8 lhs[2], rhs[2];
            for (uint j = 0; j < 2; ++j) simdgroup_load(lhs[j], a + i * 256 + tt * 8 + j * 64, 8);
            for (uint j = 0; j < 2; ++j) simdgroup_load(rhs[j], w + i * 256 + rr * 8 + j * 64, 8);
            for (uint j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(acc[j], lhs[j / 2], rhs[j % 2], acc[j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 4; ++j)
        simdgroup_store(acc[j], w + (tt + (j / 2) * 8) * 32 + rr + (j % 2) * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024; i += 128) {
        uint row = r0 + i % 32, token = t0 + i / 32;
        if (row < p.rows && token < p.tokens) {
            float value = w[i];
            if (p.has_bias) value += vectors[p.bias_offset + row];
            y[ulong(token) * p.rows + row] = value;
        }
    }
}

// Stage 8B.6. Each descriptor represents at most 32 assignments. Only the
// required 8-row fragments participate in MMA. The entire group still stages
// weights and reaches every barrier, even for a single selected token.
// One shared projection loop preserves the accumulation order in both
// paths. The final barrier makes the 32-by-64 scratch tile w readable.
#define PROJECTION_INIT \
    uint valid = d[2]; \
    uint src = ids[min(t, valid - 1)] / p.x_div; \
    threadgroup float w[2048], a[1024]; \
    simdgroup_float8x8 acc[8]; \
    for (uint j = 0; j < 8; ++j) acc[j] = make_filled_simdgroup_matrix<float,8>(0.0f);

#define PROJECTION_STEP \
        ulong xi = ulong(src) * p.cols + k + (tid % 4) * 8; \
        float4 x0 = *(device const packed_float4 *)(x + xi); \
        float4 x1 = *(device const packed_float4 *)(x + xi + 4); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        stage_weight(w, v, tid); \
        uint ai = (tid % 4) * 256 + t * 8; \
        *(threadgroup packed_float4 *)(a + ai) = x0; \
        *(threadgroup packed_float4 *)(a + ai + 4) = x1; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        uint start = (sg / 2) * 16; \
        if (start < valid) { \
            for (uint i = 0; i < 4; ++i) { \
                simdgroup_float8x8 lhs, rhs[4]; \
                for (uint j = 0; j < 4; ++j) \
                    simdgroup_load(rhs[j], w + 512 * i + (sg % 2) * 256 + j * 64, 8, ulong2(0), true); \
                simdgroup_load(lhs, a + 256 * i + start * 8, 8); \
                for (uint j = 0; j < 4; ++j) \
                    simdgroup_multiply_accumulate(acc[j], lhs, rhs[j], acc[j]); \
                if (start + 8 < valid) { \
                    simdgroup_load(lhs, a + 256 * i + start * 8 + 64, 8); \
                    for (uint j = 0; j < 4; ++j) \
                        simdgroup_multiply_accumulate(acc[4+j], lhs, rhs[j], acc[4+j]); \
                } \
            } \
        }

#define PROJECTION_STORE \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint j = 0; j < 8; ++j) \
        if ((sg / 2) * 16 + (j / 4) * 8 < valid) simdgroup_store(acc[j], w + (sg / 2) * 1024 + (j / 4) * 512 + (sg % 2) * 32 + (j % 4) * 8, 64); \
    threadgroup_barrier(mem_flags::mem_threadgroup);

#define PROJECT_TILE(DEQ) \
    PROJECTION_INIT \
    for (uint k = 0; k < p.cols; k += 32) { \
        float v[16] = {}; \
        if (r < p.rows) DEQ(base + ulong(r) * p.row_bytes, k + (tid % 2) * 16, 16u, p.cols, v); \
        PROJECTION_STEP \
    } \
    PROJECTION_STORE

// Stage 8B.10. A byte stores two adjacent 32-column sub-blocks,
// low nibble first. Decode their two scale/min pairs and load each
// packed word once. Q5_K also shares the fifth-bit plane. K-quants
// always have complete 256-column blocks. Every thread participates
// in both 32-column steps, preserving barriers and accumulation order.
#define PAIRED_TILE(FIVE) \
    PROJECTION_INIT \
    for (uint pair = 0; pair < p.cols; pair += 64) { \
        uint4 packed = 0, high = 0; \
        uint sub = (pair / 32) % 8; \
        float2 scale = 0.0f, bias = 0.0f; \
        if (r < p.rows) { \
            device const uchar *blk = base + ulong(r) * p.row_bytes + (pair / 256) * (FIVE ? 176 : 144); \
            device const uchar *sc = blk + 4; \
            uint2 scales, mins; \
            if (sub < 4) { \
                scales = uint2(sc[sub],sc[sub+1]) & 63u; \
                mins = uint2(sc[sub+4],sc[sub+5]) & 63u; \
            } else { \
                uint2 both = uint2(sc[sub+4],sc[sub+5]); \
                scales = (both & 15u) | ((uint2(sc[sub-4],sc[sub-3]) >> 6) << 4); \
                mins = (both >> 4) | ((uint2(sc[sub],sc[sub+1]) >> 6) << 4); \
            } \
            scale = ld_half(blk) * float2(scales); \
            bias = -ld_half(blk + 2) * float2(mins); \
            device const uchar *h = blk + 16 + (tid % 2) * 16; \
            device const uchar *q = h + (FIVE ? 32 : 0) + (sub / 2) * 32; \
            for (uint j = 0; j < 4; ++j) { \
                packed[j] = ld_word(q + j * 4); \
                if (FIVE) high[j] = ld_word(h + j * 4) >> sub; \
            } \
        } \
        for (uint side = 0; side < 2; ++side) { \
            uint k = pair + 32 * side; \
            float v[16]; \
            for (uint j = 0; j < 4; ++j) { \
                uint code = (packed[j] >> (side * 4)) & 0x0f0f0f0fu; \
                if (FIVE) code |= ((high[j] >> side) & 0x01010101u) << 4; \
                *(thread packed_float4 *)(v + 4*j) = fma(float4(as_type<uchar4>(code)), float4(scale[side]), float4(bias[side])); \
            } \
            PROJECTION_STEP \
        } \
    } \
    PROJECTION_STORE

#define ADAPTIVE_KERNEL(NAME, DEQ) \
kernel void NAME( \
    constant GemvParams &p [[buffer(0)]], \
    device const uchar *weights [[buffer(1)]], \
    device const float *x [[buffer(2)]], \
    device float *y [[buffer(3)]], \
    device const uint *map [[buffer(4)]], \
    uint2 tile [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    ushort sg [[simdgroup_index_in_threadgroup]]) \
{ \
    if (tile.y >= map[0]) return; \
    device const uint *d = map + 1 + p.tokens + 3 * tile.y; \
    device const uint *ids = map + 1 + d[1]; \
    device const uchar *base = weights + p.weight_offset + d[0] * p.expert_stride; \
    uint r0 = tile.x * 64, r = r0 + tid / 2, t = tid / 4; \
    PROJECT_TILE(DEQ) \
    for (uint i = tid; i < valid * 64; i += 128) { \
        uint col = r0 + i % 64; \
        if (col < p.rows) y[ulong(ids[i / 64]) * p.rows + col] = w[i]; \
    } \
}
ADAPTIVE_KERNEL(adaptive_q4_k, deq_q4_k)
ADAPTIVE_KERNEL(adaptive_q5_k, deq_q5_k)
ADAPTIVE_KERNEL(adaptive_q6_k, deq_q6_k)

// Stage 8B.7. The left 32 columns of the scratch tile are the gate and
// the right 32 are up. The halves share the input and expert index.
// Only the activated product is scattered to device memory.
struct FusedParams {
    ulong gate_offset, up_offset, gate_stride, up_stride;
    uint rows, cols, row_bytes, tokens, x_div, _pad;
};

#define FUSED_KERNEL(NAME, PROJECT) \
kernel void NAME( \
    constant FusedParams &p [[buffer(0)]], \
    device const uchar *gate [[buffer(1)]], \
    device const float *x [[buffer(2)]], \
    device float *y [[buffer(3)]], \
    device const uint *map [[buffer(4)]], \
    device const uchar *up [[buffer(5)]], \
    uint2 tile [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    ushort sg [[simdgroup_index_in_threadgroup]]) \
{ \
    if (tile.y >= map[0]) return; \
    device const uint *d = map + 1 + p.tokens + 3 * tile.y; \
    device const uint *ids = map + 1 + d[1]; \
    uint r0 = tile.x * 32, r = r0 + (tid / 2) % 32, t = tid / 4; \
    device const uchar *base = tid < 64 \
        ? gate + p.gate_offset + d[0] * p.gate_stride \
        : up + p.up_offset + d[0] * p.up_stride; \
    PROJECT \
    for (uint i = tid; i < valid * 32; i += 128) { \
        uint col = r0 + i % 32; \
        if (col < p.rows) { \
            uint slot = (i / 32) * 64 + i % 32; \
            float g = w[slot]; \
            y[ulong(ids[i / 32]) * p.rows + col] = g / (1.0f + exp(-g)) * w[slot + 32]; \
        } \
    } \
}
FUSED_KERNEL(fused_q4_k, PROJECT_TILE(deq_q4_k))
FUSED_KERNEL(fused_q5_k, PROJECT_TILE(deq_q5_k))
FUSED_KERNEL(fused_q6_k, PROJECT_TILE(deq_q6_k))
FUSED_KERNEL(paired_q4_k, PAIRED_TILE(false))
FUSED_KERNEL(paired_q5_k, PAIRED_TILE(true))
#undef FUSED_KERNEL
#undef PAIRED_TILE
#undef PROJECTION_INIT
#undef PROJECTION_STEP
#undef PROJECTION_STORE
#undef PROJECT_TILE
