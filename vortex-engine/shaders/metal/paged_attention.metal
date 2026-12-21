// paged_attention_v2: every token attends over positions 0..=position of its own sequence,
// reading keys and values from the paged KV pool through the sequence's block table.
//
// A token's context is cut into segments of SEGMENT positions, and one threadgroup of `width`
// threads (one SIMD group) computes one (segment, head, token), so a single decode token over
// a long context keeps many groups busy, not one. A group reads every key of its segment once:
//
//   1. scores: thread i scores positions i, i + width, ... of the segment into threadgroup
//      memory, and the group finds the largest, m;
//   2. the scores become the weights exp(score - m), whose sum is s;
//   3. values: thread i owns the output dimensions i, i + width, ... and sums, for each, the
//      segment's weighted values into o.
//
// The group writes (m, s, o) to `partial`. paged_attention_combine brings the segments of each
// (head, token) to their common maximum, adds them in order and divides.
//
// This is the softmax of the CPU reference with the sums taken in a different order. The
// order depends on the token's own context and on nothing else in the batch, so a token's
// output is the same, bit for bit, whatever else is computed with it.

// Positions per segment; threadgroup memory holds one float for each.
#define SEGMENT 64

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
    uint tokens;        // tokens of this call
    float scale;
    uint first_token;   // the call's first token in the batch
    uint segs;          // segments a token has room for in `partial`
    uint combine_threads;  // paged_attention_combine: threads of one threadgroup
    uint combine_width;    // paged_attention_combine: threads of one SIMD group
    uint sparse;           // 1: each token attends to the positions `lens` and `cells` name
    uint cap;              // entries of a token's row of `cells`
    uint token_major;
};

// A token's positions, as sparse.metal lists them: with the top bit of its length set, every
// position from 0; else the first entries of its row of `cells`.
#define EVERY_POSITION 0x80000000u

struct Context {
    uint len;
    bool every;
    device const uint *cells;
};

static inline Context token_context(
    constant AttnParams &p, uint token, device const uint *positions,
    device const uint *cells, device const uint *lens)
{
    Context c;
    if (p.sparse != 0u) {
        uint len = lens[token];
        c.every = (len & EVERY_POSITION) != 0u;
        c.len = len & ~EVERY_POSITION;
    } else {
        c.every = true;
        c.len = positions[token] + 1u;
    }
    c.cells = cells + ulong(token) * p.cap;
    return c;
}

static inline uint cell_at(Context c, uint j) {
    return c.every ? j : c.cells[j];
}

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
        uint i = 0;
        for (; i + 8u <= quads; i += 8u) {
            for (uint k = 0; k < 8u; k++) {
                sum += float4(q4[i + k]) * float4(half4(k4[i + k]));
            }
        }
        for (; i < quads; i++) {
            sum += float4(q4[i]) * float4(half4(k4[i]));
        }
        for (uint d = quads * 4u; d < n; d++) {
            tail += q[d] * float(k[d]);
        }
    } else {
        device const packed_float4 *k4 = (device const packed_float4 *)key;
        device const float *k = (device const float *)key;
        uint i = 0;
        for (; i + 8u <= quads; i += 8u) {
            for (uint k = 0; k < 8u; k++) {
                sum += float4(q4[i + k]) * float4(k4[i + k]);
            }
        }
        for (; i < quads; i++) {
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
    device float *partial [[buffer(2)]],
    device const uchar *pool [[buffer(3)]],
    device const uint *positions [[buffer(4)]],
    device const uint *table_offsets [[buffer(5)]],
    device const uint *block_tables [[buffer(6)]],
    device const uint *cells [[buffer(7)]],
    device const uint *lens [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    // Stage 8B.8. Adjacent groups can reuse a segment's K/V pages
    // across queries. Each query still uses its own table and limits.
    uint seg = p.token_major ? group.z : group.x;
    uint local_token = p.token_major ? group.x : group.z;
    uint head = group.y;
    uint token = p.first_token + local_token;
    Context ctx = token_context(p, token, positions, cells, lens);
    uint context = ctx.len;
    uint first = seg * SEGMENT;
    if (first >= context) {
        // Nothing of this token's context is in the segment; the combine step does not read it.
        return;
    }
    uint last = min(first + SEGMENT, context);
    uint elem = p.f16 != 0u ? 2u : 4u;
    uint token_elems = p.token_bytes / elem;
    // Query head h reads key/value head h / (heads / kv_heads).
    ulong head_offset = ulong(head / (p.heads / p.kv_heads)) * p.head_dim * elem;
    device const float *qh = q + (ulong(token) * p.heads + head) * p.head_dim;
    device const uint *table = block_tables + table_offsets[token];
    threadgroup float weights[SEGMENT];

    // 1. Scores, and the largest of them.
    float m = -INFINITY;
    for (uint j = first + lane; j < last; j += p.width) {
        uint c = cell_at(ctx, j);
        ulong at = ulong(table[c / p.block_tokens]) * p.slot_bytes
            + ulong(c % p.block_tokens) * p.token_bytes + head_offset;
        float score = dot_key(qh, pool + at + p.key_base, p.head_dim, p.f16) * p.scale;
        weights[j - first] = score;
        m = max(m, score);
    }
    m = simd_max(m);

    // 2. Weights, and their sum.
    float s = 0.0f;
    for (uint j = first + lane; j < last; j += p.width) {
        float w = exp(weights[j - first] - m);
        weights[j - first] = w;
        s += w;
    }
    s = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *dst = partial
        + ((ulong(local_token) * p.heads + head) * p.segs + seg) * (p.head_dim + 2u);
    if (lane == 0) {
        dst[0] = m;
        dst[1] = s;
    }
    // 3. Values, a block of the pool at a time; for chosen positions, one at a time.
    if (!ctx.every) {
        for (uint d = lane; d < p.head_dim; d += p.width) {
            float acc = 0.0f;
            for (uint j = first; j < last; j++) {
                uint c = cell_at(ctx, j);
                ulong at = ulong(table[c / p.block_tokens]) * p.slot_bytes
                    + ulong(c % p.block_tokens) * p.token_bytes + head_offset + p.value_base;
                float v = p.f16 != 0u ? float(((device const half *)(pool + at))[d])
                                      : ((device const float *)(pool + at))[d];
                acc += weights[j - first] * v;
            }
            dst[2u + d] = acc;
        }
        return;
    }
    for (uint d = lane; d < p.head_dim; d += p.width) {
        float acc = 0.0f;
        for (uint j = first; j < last;) {
            uint in_block = j % p.block_tokens;
            uint run = min(p.block_tokens - in_block, last - j);
            ulong at = ulong(table[j / p.block_tokens]) * p.slot_bytes
                + ulong(in_block) * p.token_bytes + head_offset + p.value_base;
            threadgroup const float *w = weights + (j - first);
            if (p.f16 != 0u) {
                device const half *v = (device const half *)(pool + at) + d;
                uint t = 0;
                for (; t + 16u <= run; t += 16u) {
                    for (uint k = 0; k < 16u; k++) {
                        acc += w[t + k] * float(v[(t + k) * token_elems]);
                    }
                }
                for (; t < run; t++) {
                    acc += w[t] * float(v[t * token_elems]);
                }
            } else {
                device const float *v = (device const float *)(pool + at) + d;
                uint t = 0;
                for (; t + 16u <= run; t += 16u) {
                    for (uint k = 0; k < 16u; k++) {
                        acc += w[t + k] * v[(t + k) * token_elems];
                    }
                }
                for (; t < run; t++) {
                    acc += w[t] * v[t * token_elems];
                }
            }
            j += run;
        }
        dst[2u + d] = acc;
    }
}

// paged_attention_combine: the attention output of each (head, token) from its segments'
// (m, s, o). Segment i's sums were taken against its own maximum m_i; exp(m_i - M) brings them
// to the largest, M (and is exactly 1 for the segment that holds it).
//
// One threadgroup of `combine_threads` threads (the head's dimensions, rounded up to whole
// SIMD groups) per (head, token):
//
//   1. every SIMD group finds M, its threads sharing out the segments;
//   2. COMBINE_STRIP segments at a time, the first threads compute a segment's worth
//      exp(m_i - M) each, into threadgroup memory, and then thread d adds the strip to its
//      sums for dimension d, in the segments' order.

// Segments whose worths threadgroup memory holds at a time.
#define COMBINE_STRIP 8

kernel void paged_attention_combine(
    constant AttnParams &p [[buffer(0)]],
    device const float *partial [[buffer(1)]],
    device float *out [[buffer(2)]],
    device const uint *positions [[buffer(3)]],
    device const uint *cells [[buffer(4)]],
    device const uint *lens [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_id [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float worth[COMBINE_STRIP];
    uint head = group.x;
    uint token = p.first_token + group.y;
    uint context = token_context(p, token, positions, cells, lens).len;
    uint segs = (context + SEGMENT - 1u) / SEGMENT;
    uint stride = p.head_dim + 2u;
    device const float *base = partial + (ulong(group.y) * p.heads + head) * p.segs * stride;

    // 1. The largest maximum.
    float largest = -INFINITY;
    for (uint i = lane; i < segs; i += p.combine_width) {
        largest = max(largest, base[i * stride]);
    }
    largest = simd_max(largest);

    // 2. A strip of segments at a time.
    uint d = thread_id;
    float s = 0.0f;
    float o = 0.0f;
    for (uint strip = 0; strip < segs; strip += COMBINE_STRIP) {
        uint end = min(strip + COMBINE_STRIP, segs);
        // The last strip's worths are no longer being read.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thread_id < COMBINE_STRIP) {
            // Past the last segment: no worth, and (below) the last segment's sums again.
            float m = base[min(strip + thread_id, end - 1u) * stride];
            float w = m == largest ? 1.0f : exp(m - largest);
            worth[thread_id] = strip + thread_id < end ? w : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < p.head_dim) {
            for (uint e = 0; e < COMBINE_STRIP; e++) {
                device const float *part = base + min(strip + e, end - 1u) * stride;
                s += worth[e] * part[1];
                o += worth[e] * part[2u + d];
            }
        }
    }
    if (d < p.head_dim) {
        out[(ulong(token) * p.heads + head) * p.head_dim + d] = o / s;
    }
}
