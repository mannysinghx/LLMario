// paged_attention_v1: every token attends over positions 0..=position of its own sequence,
// reading keys and values from the paged KV pool through the sequence's block table.
//
// One threadgroup of `width` threads (one SIMD group) per (head, token). Thread i takes the
// positions i, i + width, ... . The softmax is computed in two passes over the keys, so no
// buffer of scores is needed however long the context is: first the largest score, then
// `exp(score - largest)` as the weight of each value. Each thread accumulates its share of
// the output in `acc`; the shares are summed across the group at the end.

#define MAX_HEAD_DIM 256

struct AttnParams {
    ulong slot_bytes;   // bytes between pool slots
    ulong key_base;     // offset of this layer's keys in a block
    ulong value_base;   // offset of this layer's values in a block
    uint token_bytes;   // one token's keys (all key/value heads)
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint block_tokens;
    uint f16;           // 1: the pool holds half floats; 0: floats
    uint width;
    uint tokens;
    float scale;
    uint _pad;
};

static inline float dot_kv(device const float *q, device const uchar *kv, uint n, uint f16) {
    float s = 0.0f;
    if (f16 != 0u) {
        device const half *h = (device const half *)kv;
        for (uint d = 0; d < n; d++) {
            s += q[d] * float(h[d]);
        }
    } else {
        device const float *f = (device const float *)kv;
        for (uint d = 0; d < n; d++) {
            s += q[d] * f[d];
        }
    }
    return s;
}

kernel void paged_attention_v1(
    constant AttnParams &p [[buffer(0)]],
    device const float *q [[buffer(1)]],
    device float *out [[buffer(2)]],
    device const uchar *pool [[buffer(3)]],
    device const uint *positions [[buffer(4)]],
    device const uint *table_offsets [[buffer(5)]],
    device const uint *block_tables [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint head = group.y;
    uint token = group.z;
    uint context = positions[token] + 1u;
    uint elem = p.f16 != 0u ? 2u : 4u;
    // Query head h reads key/value head h / (heads / kv_heads).
    ulong head_offset = ulong(head / (p.heads / p.kv_heads)) * p.head_dim * elem;
    device const float *qh = q + (ulong(token) * p.heads + head) * p.head_dim;
    device const uint *table = block_tables + table_offsets[token];

    float best = -INFINITY;
    for (uint j = lane; j < context; j += p.width) {
        ulong at = ulong(table[j / p.block_tokens]) * p.slot_bytes
            + ulong(j % p.block_tokens) * p.token_bytes + head_offset;
        best = max(best, dot_kv(qh, pool + at + p.key_base, p.head_dim, p.f16) * p.scale);
    }
    best = simd_max(best);

    float acc[MAX_HEAD_DIM];
    for (uint d = 0; d < p.head_dim; d++) {
        acc[d] = 0.0f;
    }
    float sum = 0.0f;
    for (uint j = lane; j < context; j += p.width) {
        ulong at = ulong(table[j / p.block_tokens]) * p.slot_bytes
            + ulong(j % p.block_tokens) * p.token_bytes + head_offset;
        float w = exp(dot_kv(qh, pool + at + p.key_base, p.head_dim, p.f16) * p.scale - best);
        sum += w;
        if (p.f16 != 0u) {
            device const half *v = (device const half *)(pool + at + p.value_base);
            for (uint d = 0; d < p.head_dim; d++) {
                acc[d] += w * float(v[d]);
            }
        } else {
            device const float *v = (device const float *)(pool + at + p.value_base);
            for (uint d = 0; d < p.head_dim; d++) {
                acc[d] += w * v[d];
            }
        }
    }
    float inverse = 1.0f / simd_sum(sum);
    device float *o = out + (ulong(token) * p.heads + head) * p.head_dim;
    for (uint d = 0; d < p.head_dim; d++) {
        float total = simd_sum(acc[d]);
        if (lane == 0) {
            o[d] = total * inverse;
        }
    }
}
