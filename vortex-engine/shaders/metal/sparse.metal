// Qwen4's sparse attention (stage 7 part D3), as the CPU reference computes it
// (cpu/sparse.rs): each indexed layer's raw keys and pooled keys in the KV blocks, and each
// token's choice of positions, which paged_attention_v2 then attends over.
//
// A token's choice is `lens[token]` positions: with the top bit set, every position from 0
// (the token sees no more groups than it may choose), else the first `lens[token]` entries of
// its row of `cells`, in increasing order.

struct IndexParams {
    ulong slot_bytes;   // bytes between pool slots
    ulong raw_base;     // offset in a block of this layer's raw key of the block's token 0
    ulong pool_base;    // offset in a block of this layer's pooled key of the block's group 0
    uint key_bytes;     // one key as stored
    uint dim;
    uint heads;         // the indexer's query heads
    uint pool;          // positions a group
    uint best;          // groups a token chooses: top_k / pool
    uint block_tokens;
    uint f16;
    uint tokens;
    uint rope_dims;
    uint cap;           // entries of a token's row of `cells`
    uint max_groups;    // entries of a token's row of `scores` and `chosen`
    uint threads;       // index_select: threads of one threadgroup
    float eps;
    float scale;        // 1 / sqrt(dim)
    uint k_norm_offset; // in floats, into the vectors buffer
    uint _pad;
};

#define EVERY_POSITION 0x80000000u

static inline float load_key(device const uchar *at, uint d, uint f16) {
    return f16 != 0u ? float(((device const half *)at)[d]) : ((device const float *)at)[d];
}

static inline void store_key(device uchar *at, uint d, float v, uint f16) {
    if (f16 != 0u) {
        ((device half *)at)[d] = half(v);
    } else {
        ((device float *)at)[d] = v;
    }
}

// Step 1: every token's raw key, as it is, into its slot. One thread per (element, token).
kernel void index_store_raw(
    constant IndexParams &p [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device uchar *pool [[buffer(2)]],
    device const uint *slot_mapping [[buffer(3)]],
    uint2 id [[thread_position_in_grid]])
{
    if (id.x >= p.dim || id.y >= p.tokens) {
        return;
    }
    uint target = slot_mapping[id.y];
    device uchar *at = pool + ulong(target / p.block_tokens) * p.slot_bytes + p.raw_base
        + ulong(target % p.block_tokens) * p.key_bytes;
    store_key(at, id.x, k[ulong(id.y) * p.dim + id.x], p.f16);
}

// Step 2: the pooled key of every group a token completes: the mean of the group's raw keys as
// stored (summed in order, times 1 / pool), RMS-normed with k_norm, its first rope_dims
// dimensions turned (half-split) to the group's first position. One thread per token.
kernel void index_pool_keys(
    constant IndexParams &p [[buffer(0)]],
    device uchar *pool [[buffer(1)]],
    device const uint *positions [[buffer(2)]],
    device const uint *table_offsets [[buffer(3)]],
    device const uint *block_tables [[buffer(4)]],
    device const float *rope [[buffer(5)]],
    device const float *vectors [[buffer(6)]],
    device float *scratch [[buffer(7)]],
    uint token [[thread_position_in_grid]])
{
    if (token >= p.tokens) {
        return;
    }
    uint pos = positions[token];
    if ((pos + 1u) % p.pool != 0u) {
        return;
    }
    uint first = pos + 1u - p.pool;
    ulong block = ulong(block_tables[table_offsets[token] + pos / p.block_tokens]) * p.slot_bytes;
    device float *sum = scratch + ulong(token) * p.dim;
    for (uint m = 0; m < p.pool; m++) {
        device const uchar *raw = pool + block + p.raw_base
            + ulong(first % p.block_tokens + m) * p.key_bytes;
        for (uint d = 0; d < p.dim; d++) {
            float v = load_key(raw, d, p.f16);
            sum[d] = m == 0u ? v : sum[d] + v;
        }
    }
    float inv = 1.0f / float(p.pool);
    float squares = 0.0f;
    for (uint d = 0; d < p.dim; d++) {
        sum[d] *= inv;
        squares += sum[d] * sum[d];
    }
    float scale = 1.0f / sqrt(squares / float(p.dim) + p.eps);
    device const float *w = vectors + p.k_norm_offset;
    for (uint d = 0; d < p.dim; d++) {
        sum[d] = sum[d] * scale * w[d];
    }
    device const float *cs = rope + ulong(first) * p.rope_dims;
    uint half_dims = p.rope_dims / 2u;
    for (uint i = 0; i < half_dims; i++) {
        float c = cs[2u * i];
        float s = cs[2u * i + 1u];
        float a = sum[i];
        float b = sum[i + half_dims];
        sum[i] = a * c - b * s;
        sum[i + half_dims] = a * s + b * c;
    }
    device uchar *at = pool + block + p.pool_base
        + ulong((pos % p.block_tokens) / p.pool) * p.key_bytes;
    for (uint d = 0; d < p.dim; d++) {
        store_key(at, d, sum[d], p.f16);
    }
}

// Scores ordered as the CPU's selection orders them: by f32::total_cmp.
static inline int total_order(float x) {
    int i = as_type<int>(x);
    return i ^ int(uint(i >> 31) >> 1);
}

// Steps 4 and 5: each token's scores and choice. One threadgroup per token: its threads score
// the visible groups (the sum over heads of max(q_h . key, 0) / sqrt(dim)), then each group's
// rank among them (a higher score first; equal scores to the earlier group) decides whether
// it is one of the `best`; the first thread lists the chosen groups' positions, then the
// token's incomplete group, and counts the choice and whether a tie decided it.
kernel void index_select(
    constant IndexParams &p [[buffer(0)]],
    device const float *q [[buffer(1)]],
    device const uchar *pool [[buffer(2)]],
    device const uint *positions [[buffer(3)]],
    device const uint *table_offsets [[buffer(4)]],
    device const uint *block_tables [[buffer(5)]],
    device float *scores [[buffer(6)]],
    device uint *chosen [[buffer(7)]],
    device uint *cells [[buffer(8)]],
    device uint *lens [[buffer(9)]],
    device atomic_uint *counters [[buffer(10)]],
    uint token [[threadgroup_position_in_grid]],
    ushort thread_id [[thread_index_in_threadgroup]])
{
    uint pos = positions[token];
    uint visible = (pos + 1u) / p.pool;
    if (visible <= p.best) {
        if (thread_id == 0) {
            lens[token] = EVERY_POSITION | (pos + 1u);
        }
        return;
    }
    device const uint *table = block_tables + table_offsets[token];
    device const float *query = q + ulong(token) * p.heads * p.dim;
    device float *sc = scores + ulong(token) * p.max_groups;
    device uint *ch = chosen + ulong(token) * p.max_groups;
    for (uint g = thread_id; g < visible; g += p.threads) {
        uint c = g * p.pool;
        device const uchar *key = pool + ulong(table[c / p.block_tokens]) * p.slot_bytes
            + p.pool_base + ulong((c % p.block_tokens) / p.pool) * p.key_bytes;
        float total = 0.0f;
        for (uint h = 0; h < p.heads; h++) {
            float dot = 0.0f;
            for (uint d = 0; d < p.dim; d++) {
                dot = fma(query[h * p.dim + d], load_key(key, d, p.f16), dot);
            }
            total += max(dot, 0.0f) * p.scale;
        }
        sc[g] = total;
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint g = thread_id; g < visible; g += p.threads) {
        int mine = total_order(sc[g]);
        uint rank = 0;
        for (uint o = 0; o < visible; o++) {
            int other = total_order(sc[o]);
            rank += (other > mine || (other == mine && o < g)) ? 1u : 0u;
        }
        ch[g] = rank < p.best ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (thread_id != 0) {
        return;
    }
    device uint *out = cells + ulong(token) * p.cap;
    uint n = 0;
    float lowest_in = INFINITY;
    float highest_out = -INFINITY;
    for (uint g = 0; g < visible; g++) {
        if (ch[g] != 0u) {
            lowest_in = min(lowest_in, sc[g]);
            for (uint c = 0; c < p.pool; c++) {
                out[n++] = g * p.pool + c;
            }
        } else {
            highest_out = max(highest_out, sc[g]);
        }
    }
    uint tail = (pos + 1u) % p.pool;
    for (uint c = pos + 1u - tail; c <= pos; c++) {
        out[n++] = c;
    }
    lens[token] = n;
    atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
    if (lowest_in == highest_out) {
        atomic_fetch_add_explicit(&counters[1], 1u, memory_order_relaxed);
    }
}
