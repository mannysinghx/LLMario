// One threadgroup builds a compact index shared by gate, up and down.
// Layout: tile count, tokens*k original assignment indices, then triples
// (expert, offset in indices, valid rows). Scatter order within an expert
// is immaterial: every output goes back to its original (token, choice).
struct GroupParams { uint experts, k, tokens, tile_width; };

kernel void moe_group(
    constant GroupParams &p [[buffer(0)]],
    device const uint *picks [[buffer(1)]],
    device uint *map [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint cursor[256];
    uint n = p.tokens * p.k;
    atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n; i += 256)
        atomic_fetch_add_explicit(&cursor[picks[i]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint base = 0, tiles = 0;
        for (uint e = 0; e < p.experts; ++e) {
            uint count = atomic_load_explicit(&cursor[e], memory_order_relaxed);
            atomic_store_explicit(&cursor[e], base, memory_order_relaxed);
            for (uint j = 0; j < count; j += p.tile_width) {
                device uint *d = map + 1 + n + 3 * tiles++;
                d[0] = e;
                d[1] = base + j;
                d[2] = min(p.tile_width, count - j);
            }
            base += count;
        }
        map[0] = tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n; i += 256) {
        uint slot = atomic_fetch_add_explicit(&cursor[picks[i]], 1u, memory_order_relaxed);
        map[1 + slot] = i;
    }
}

// 64 output features x 16 assignments. Each SIMD group owns 16 features.
// K is a multiple of 256 for K-quants. Stage weights and activations as
// floats to avoid rounding dequantized values through half precision.
#define GROUPED_KERNEL(NAME, DEQ) \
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
    uint r0 = tile.x * 64, r = r0 + tid / 2, t = tid / 8; \
    uint valid = d[2]; \
    uint src = ids[min(t, valid - 1)] / p.x_div; \
    threadgroup float w[64 * 32]; \
    threadgroup float a[16 * 32]; \
    simdgroup_float8x8 sum[4]; \
    for (uint j = 0; j < 4; j++) sum[j] = make_filled_simdgroup_matrix<float,8>(0.0f); \
    for (uint k = 0; k < p.cols; k += 32) { \
        float v[16] = {}; \
        if (r < p.rows) DEQ(base + ulong(r) * p.row_bytes, k + (tid % 2) * 16, 16u, p.cols, v); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint j = 0; j < 16; j++) w[tid * 16 + j] = v[j]; \
        for (uint j = 0; j < 4; j++) a[tid * 4 + j] = x[ulong(src) * p.cols + k + (tid % 8) * 4 + j]; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = 0; i < 32; i += 8) { \
            simdgroup_float8x8 lhs[2], rhs[2]; \
            for (uint j = 0; j < 2; j++) { \
                simdgroup_load(lhs[j], a + j * 256 + i, 32); \
                simdgroup_load(rhs[j], w + (sg * 16 + j * 8) * 32 + i, 32, ulong2(0), true); \
            } \
            for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(sum[j], lhs[j/2], rhs[j%2], sum[j]); \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint j = 0; j < 4; j++) simdgroup_store(sum[j], w + (j/2) * 512 + sg * 16 + (j%2) * 8, 64); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint i = tid; i < valid * 64; i += 128) { \
        uint col = r0 + i % 64; \
        if (col < p.rows) y[ulong(ids[i / 64]) * p.rows + col] = w[i]; \
    } \
}

GROUPED_KERNEL(grouped_q4_k, deq_q4_k)
GROUPED_KERNEL(grouped_q5_k, deq_q5_k)
GROUPED_KERNEL(grouped_q6_k, deq_q6_k)
