// paged_attention_v2: every token attends over positions 0..=position of its own sequence,
// reading keys and values from the paged KV pool through the sequence's block table.
//
// A token's context is cut into segments of `seg_tokens` positions, and one threadgroup of
// `width` threads (one SIMD group) computes one (segment, head, token), so a single decode
// token over a long context keeps many groups busy, not one.
//
// A group walks its segment in chunks of CHUNK positions, reading every key once:
//
//   1. scores: thread i scores the chunk's positions i, i + width, ... into threadgroup memory;
//   2. the running maximum `m` moves up to the chunk's largest score. What has been summed so
//      far was weighted by exp(score - old m), so it is multiplied by exp(old m - new m);
//   3. the scores become the weights exp(score - m), and their sum is added to `s`;
//   4. values: thread i owns the output dimensions i, i + width, ... and adds, for each, the
//      chunk's weighted values to `o`.
//
// After the last chunk the group holds, for its segment, m, s = sum of exp(score - m) and
// o = sum of exp(score - m) * value. With one segment per token it writes o / s, the
// attention output. With several it writes (m, s, o) to `partial`, and paged_attention_combine
// brings the segments of each (head, token) to their common maximum and divides.
//
// This is the softmax of the CPU reference with the sums taken in a different order.

#define MAX_HEAD_DIM 256
// Positions scored per round; threadgroup memory holds one float for each.
#define CHUNK 64
// Output dimensions one thread can own: MAX_HEAD_DIM / the narrowest SIMD group (32).
#define MAX_LANE_DIMS 8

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
    uint seg_tokens;    // positions per segment: a multiple of block_tokens
    uint segs;          // segments a token has room for in `partial`; 1: write the output
    uint _pad;
};

// q . key over `n` elements, four at a time. The pool's elements are aligned for their type,
// and so is every head: offsets in a block are multiples of the element size.
static inline float dot_key(device const float *q, device const uchar *key, uint n, uint f16) {
    uint quads = n / 4u;
    device const packed_float4 *q4 = (device const packed_float4 *)q;
    float4 sum = float4(0.0f);
    float tail = 0.0f;
    if (f16 != 0u) {
        device const packed_half4 *k4 = (device const packed_half4 *)key;
        device const half *k = (device const half *)key;
        for (uint i = 0; i < quads; i++) {
            sum += float4(q4[i]) * float4(half4(k4[i]));
        }
        for (uint d = quads * 4u; d < n; d++) {
            tail += q[d] * float(k[d]);
        }
    } else {
        device const packed_float4 *k4 = (device const packed_float4 *)key;
        device const float *k = (device const float *)key;
        for (uint i = 0; i < quads; i++) {
            sum += float4(q4[i]) * float4(k4[i]);
        }
        for (uint d = quads * 4u; d < n; d++) {
            tail += q[d] * k[d];
        }
    }
    return sum.x + sum.y + sum.z + sum.w + tail;
}

kernel void paged_attention_v2(
    constant AttnParams &p [[buffer(0)]],
    device const float *q [[buffer(1)]],
    device float *out [[buffer(2)]],
    device const uchar *pool [[buffer(3)]],
    device const uint *positions [[buffer(4)]],
    device const uint *table_offsets [[buffer(5)]],
    device const uint *block_tables [[buffer(6)]],
    device float *partial [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint seg = group.x;
    uint head = group.y;
    uint token = group.z;
    uint context = positions[token] + 1u;
    uint first = seg * p.seg_tokens;
    if (first >= context) {
        // Nothing of this token's context is in the segment; the combine step does not read it.
        return;
    }
    uint last = min(first + p.seg_tokens, context);
    uint elem = p.f16 != 0u ? 2u : 4u;
    uint token_elems = p.token_bytes / elem;
    // Query head h reads key/value head h / (heads / kv_heads).
    ulong head_offset = ulong(head / (p.heads / p.kv_heads)) * p.head_dim * elem;
    device const float *qh = q + (ulong(token) * p.heads + head) * p.head_dim;
    device const uint *table = block_tables + table_offsets[token];

    threadgroup float weights[CHUNK];
    float o[MAX_LANE_DIMS];
    for (uint k = 0; k < MAX_LANE_DIMS; k++) {
        o[k] = 0.0f;
    }
    float m = -INFINITY;
    float s = 0.0f;

    for (uint c0 = first; c0 < last; c0 += CHUNK) {
        uint c1 = min(c0 + CHUNK, last);

        // 1. Scores, and the largest of them.
        float top = -INFINITY;
        for (uint j = c0 + lane; j < c1; j += p.width) {
            ulong at = ulong(table[j / p.block_tokens]) * p.slot_bytes
                + ulong(j % p.block_tokens) * p.token_bytes + head_offset;
            float score = dot_key(qh, pool + at + p.key_base, p.head_dim, p.f16) * p.scale;
            weights[j - c0] = score;
            top = max(top, score);
        }
        top = simd_max(top);

        // 2. The running maximum, and what the sums so far are worth against it.
        float raised = max(m, top);
        float carry = exp(m - raised);
        m = raised;

        // 3. Weights, and their sum.
        float sum = 0.0f;
        for (uint j = c0 + lane; j < c1; j += p.width) {
            float w = exp(weights[j - c0] - m);
            weights[j - c0] = w;
            sum += w;
        }
        s = s * carry + simd_sum(sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Values, a block of the pool at a time.
        for (uint k = 0, d = lane; d < p.head_dim; k++, d += p.width) {
            float acc = 0.0f;
            for (uint j = c0; j < c1;) {
                uint in_block = j % p.block_tokens;
                uint run = min(p.block_tokens - in_block, c1 - j);
                ulong at = ulong(table[j / p.block_tokens]) * p.slot_bytes
                    + ulong(in_block) * p.token_bytes + head_offset + p.value_base;
                threadgroup const float *w = weights + (j - c0);
                if (p.f16 != 0u) {
                    device const half *v = (device const half *)(pool + at) + d;
                    for (uint t = 0; t < run; t++) {
                        acc += w[t] * float(v[t * token_elems]);
                    }
                } else {
                    device const float *v = (device const float *)(pool + at) + d;
                    for (uint t = 0; t < run; t++) {
                        acc += w[t] * v[t * token_elems];
                    }
                }
                j += run;
            }
            o[k] = o[k] * carry + acc;
        }
        // The next round's scores go where these weights are still being read.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.segs == 1u) {
        device float *dst = out + (ulong(token) * p.heads + head) * p.head_dim;
        float inverse = 1.0f / s;
        for (uint k = 0, d = lane; d < p.head_dim; k++, d += p.width) {
            dst[d] = o[k] * inverse;
        }
        return;
    }
    device float *dst = partial
        + ((ulong(token) * p.heads + head) * p.segs + seg) * (p.head_dim + 2u);
    if (lane == 0) {
        dst[0] = m;
        dst[1] = s;
    }
    for (uint k = 0, d = lane; d < p.head_dim; k++, d += p.width) {
        dst[2u + d] = o[k];
    }
}

// paged_attention_combine: the attention output of each (head, token) from its segments'
// (m, s, o). Segment i's sums were taken against its own maximum m_i; exp(m_i - M) brings them
// to the largest, M. One thread per (dimension, head, token).
kernel void paged_attention_combine(
    constant AttnParams &p [[buffer(0)]],
    device const float *partial [[buffer(1)]],
    device float *out [[buffer(2)]],
    device const uint *positions [[buffer(3)]],
    uint3 id [[thread_position_in_grid]])
{
    uint d = id.x;
    uint head = id.y;
    uint token = id.z;
    if (d >= p.head_dim || head >= p.heads || token >= p.tokens) {
        return;
    }
    uint context = positions[token] + 1u;
    uint segs = (context + p.seg_tokens - 1u) / p.seg_tokens;
    uint stride = p.head_dim + 2u;
    device const float *base = partial + (ulong(token) * p.heads + head) * p.segs * stride;

    float largest = -INFINITY;
    for (uint i = 0; i < segs; i++) {
        largest = max(largest, base[i * stride]);
    }
    float s = 0.0f;
    float o = 0.0f;
    for (uint i = 0; i < segs; i++) {
        device const float *part = base + i * stride;
        float worth = exp(part[0] - largest);
        s += worth * part[1];
        o += worth * part[2u + d];
    }
    out[(ulong(token) * p.heads + head) * p.head_dim + d] = o / s;
}
