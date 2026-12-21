// The small kernels around the four named ones.

// kv_store: writes each token's keys and values (keys already rotated) to its place in the
// pool, converting to the pool's element type. One thread per (element, token).
struct KvStoreParams {
    ulong slot_bytes;
    ulong key_base;
    ulong value_base;
    uint token_bytes;
    uint kv_dim;        // elements of one token's keys: kv_heads * head_dim
    uint block_tokens;
    uint f16;
    uint tokens;
    uint _pad;
};

kernel void kv_store(
    constant KvStoreParams &p [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device uchar *pool [[buffer(3)]],
    device const uint *slot_mapping [[buffer(4)]],
    uint2 id [[thread_position_in_grid]])
{
    if (id.x >= p.kv_dim || id.y >= p.tokens) {
        return;
    }
    uint target = slot_mapping[id.y];
    ulong at = ulong(target / p.block_tokens) * p.slot_bytes
        + ulong(target % p.block_tokens) * p.token_bytes;
    ulong src = ulong(id.y) * p.kv_dim + id.x;
    if (p.f16 != 0u) {
        ((device half *)(pool + at + p.key_base))[id.x] = half(k[src]);
        ((device half *)(pool + at + p.value_base))[id.x] = half(v[src]);
    } else {
        ((device float *)(pool + at + p.key_base))[id.x] = k[src];
        ((device float *)(pool + at + p.value_base))[id.x] = v[src];
    }
}

// swiglu: gate = silu(gate) * up.
kernel void swiglu(
    constant uint &count [[buffer(0)]],
    device float *gate [[buffer(1)]],
    device const float *up [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    if (id >= count) {
        return;
    }
    float g = gate[id];
    gate[id] = g / (1.0f + exp(-g)) * up[id];
}

// split_query_gate: gated attention's query projection gives each head its query and its
// gate side by side, [q_h | gate_h]; this copies them apart. One thread per (element of the
// queries, token).
kernel void split_query_gate(
    constant uint2 &p [[buffer(0)]],  // (q_dim, head_dim)
    device const float *packed [[buffer(1)]],
    device float *q [[buffer(2)]],
    device float *gate [[buffer(3)]],
    uint2 id [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]])
{
    uint q_dim = p.x;
    uint head_dim = p.y;
    if (id.x >= q_dim) {
        return;
    }
    uint head = id.x / head_dim;
    uint i = id.x % head_dim;
    ulong src = ulong(id.y) * 2u * q_dim + ulong(head) * 2u * head_dim + i;
    ulong dst = ulong(id.y) * q_dim + id.x;
    q[dst] = packed[src];
    gate[dst] = packed[src + head_dim];
}

// output_gate: attn *= sigmoid(gate), element by element.
kernel void output_gate(
    constant uint &count [[buffer(0)]],
    device float *attn [[buffer(1)]],
    device const float *gate [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    if (id >= count) {
        return;
    }
    attn[id] = attn[id] * (1.0f / (1.0f + exp(-gate[id])));
}

// half_selftest: what this GPU does with half floats, for the test that compares it with the
// host's conversions. For each 16-bit pattern i: out_exact[i] = half_bits_to_float(i) and
// out_native[i] = the GPU's own conversion. For each float in[i]: out_half[i] = half(in[i]).
kernel void half_selftest(
    constant uint &count [[buffer(0)]],
    device const float *in [[buffer(1)]],
    device uint *out_exact [[buffer(2)]],
    device uint *out_native [[buffer(3)]],
    device ushort *out_half [[buffer(4)]],
    uint id [[thread_position_in_grid]])
{
    if (id < 65536u) {
        out_exact[id] = as_type<uint>(half_bits_to_float(id));
        out_native[id] = as_type<uint>(float(as_type<half>(ushort(id))));
    }
    if (id < count) {
        out_half[id] = as_type<ushort>(half(in[id]));
    }
}
