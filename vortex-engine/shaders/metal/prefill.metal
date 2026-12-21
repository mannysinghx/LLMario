// Stage 8B.3. One SIMD group owns a (value head, state row) across
// every sequence slot. Each lane keeps four contiguous columns in registers.
// A sequence can return after another sequence in the same batch. Flush at
// slot boundaries and reload the next slot using the same owning lanes.
kernel void delta_simd128(
    constant DeltaParams &p [[buffer(0)]],
    device const float *conv [[buffer(1)]],
    device const float *beta [[buffer(2)]],
    device const float *alpha [[buffer(3)]],
    device float *state [[buffer(4)]],
    device const uint *slots [[buffer(5)]],
    device const float *vectors [[buffer(6)]],
    device float *out [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint h = group.y, j = group.x;
    uint c = 4u * lane;
    ulong row = p.layer_base + p.conv_len + (ulong(h) * 128 + j) * 128 + c;
    float dt = vectors[p.dt_offset + h], a = vectors[p.a_offset + h];
    uint slot = slots[0];
    device float *s = state + ulong(slot) * p.slot_len + row;
    float4 local = float4(s[0], s[1], s[2], s[3]);
    for (uint i = 0; i < p.tokens; ++i) {
        if (slots[i] != slot) {
            for (uint u = 0; u < 4; ++u) s[u] = local[u];
            slot = slots[i];
            s = state + ulong(slot) * p.slot_len + row;
            local = float4(s[0], s[1], s[2], s[3]);
        }
        device const float *src = conv + ulong(i) * p.channels;
        device const float *q = src + (h % p.k_heads) * 128 + c;
        device const float *k = q + p.k_heads * 128;
        float4 key = float4(k[0], k[1], k[2], k[3]);
        float4 query = float4(q[0], q[1], q[2], q[3]);
        ulong idx = ulong(i) * p.v_heads + h;
        float x = alpha[idx] + dt;
        float soft = x > 20.0f ? x : log(1.0f + exp(x));
        local *= exp(soft * a);
        float vk = simd_sum(dot(local, key));
        float v = src[(2 * p.k_heads + h) * 128 + j];
        local = fma(float4((v - vk) * sigmoid_f(beta[idx])), key, local);
        float value = simd_sum(dot(local, query));
        if (lane == 0) out[idx * 128 + j] = value * (1.0f / sqrt(128.0f));
    }
    for (uint u = 0; u < 4; ++u) s[u] = local[u];
}

// Stage 8B.13. A SIMD group owns four consecutive state rows. Share
// query, key, decay and gate while keeping each row's reduction order.
// Each lane owns the same four columns across slot changes.
kernel void delta_rows128(
    constant DeltaParams &p [[buffer(0)]],
    device const float *conv [[buffer(1)]],
    device const float *beta [[buffer(2)]],
    device const float *alpha [[buffer(3)]],
    device float *state [[buffer(4)]],
    device const uint *slots [[buffer(5)]],
    device const float *vectors [[buffer(6)]],
    device float *out [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint h = group.y, j = group.x * 4;
    uint c = 4u * lane;
    ulong row = p.layer_base + p.conv_len + (ulong(h) * 128 + j) * 128 + c;
    float dt = vectors[p.dt_offset + h], a = vectors[p.a_offset + h];
    uint slot = slots[0];
    device float *s = state + ulong(slot) * p.slot_len + row;
    float4 rows[4];
    for (uint r = 0; r < 4; ++r)
        rows[r] = *(device const packed_float4 *)(s + r * 128);
    for (uint i = 0; i < p.tokens; ++i) {
        if (slots[i] != slot) {
            for (uint r = 0; r < 4; ++r)
                *(device packed_float4 *)(s + r * 128) = rows[r];
            slot = slots[i];
            s = state + ulong(slot) * p.slot_len + row;
            for (uint r = 0; r < 4; ++r)
                rows[r] = *(device const packed_float4 *)(s + r * 128);
        }
        device const float *src = conv + ulong(i) * p.channels;
        device const float *q = src + (h % p.k_heads) * 128 + c;
        device const float *k = q + p.k_heads * 128;
        float4 key = float4(k[0], k[1], k[2], k[3]);
        float4 query = float4(q[0], q[1], q[2], q[3]);
        ulong idx = ulong(i) * p.v_heads + h;
        float x = alpha[idx] + dt;
        float soft = x > 20.0f ? x : log(1.0f + exp(x));
        float decay = exp(soft * a);
        float gate = sigmoid_f(beta[idx]);
        float4 v = *(device const packed_float4 *)(src + (2 * p.k_heads + h) * 128 + j);
        float4 values;
        for (uint r = 0; r < 4; ++r) {
            rows[r] *= decay;
            float vk = simd_sum(dot(rows[r], key));
            rows[r] = fma(float4((v[r] - vk) * gate), key, rows[r]);
            values[r] = simd_sum(dot(rows[r], query));
        }
        if (lane == 0)
            *(device packed_float4 *)(out + idx * 128 + j) = values * (1.0f / sqrt(128.0f));
    }
    for (uint r = 0; r < 4; ++r)
        *(device packed_float4 *)(s + r * 128) = rows[r];
}

// One SIMD group per (token, head). All lanes read their four values
// before the reduction, so normalization can safely overwrite them.
kernel void delta_gate128(
    constant DeltaParams &p [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *vectors [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    ulong base = (ulong(group.y) * p.v_heads + group.x) * 128;
    float v[4], sq = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        v[i] = out[base + 32 * i + lane];
        sq = fma(v[i], v[i], sq);
    }
    float scale = 1.0f / sqrt(simd_sum(sq) / 128.0f + p.eps);
    for (uint i = 0; i < 4; ++i) {
        uint j = 32 * i + lane;
        out[base + j] = v[i] * scale * vectors[p.norm_offset + j] * sigmoid_f(z[base + j]);
    }
}

// Stage 8B.4. A 64-feature x 32-token tile, with four SIMD groups each
// producing 32 features x 16 tokens. Both inputs and accumulators are FP32.
// Reuse the weights' staging memory for the output tile after the last K step.
kernel void dense_simd_q8_0(
    constant GemvParams &p [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    device const float *vectors [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = 64 * tile.x, t0 = 32 * tile.y;
    uint r = r0 + tid / 2, t = t0 + tid / 4;
    uint rr = (sg % 2) * 32, tt = (sg / 2) * 16;
    threadgroup float w[64 * 32];
    threadgroup float a[32 * 32];
    simdgroup_float8x8 acc[8];
    for (uint j = 0; j < 8; ++j) acc[j] = make_filled_simdgroup_matrix<float,8>(0.0f);
    for (uint k = 0; k < p.cols; k += 32) {
        float vals[16] = {};
        if (r < p.rows) {
            deq_q8_0(weights + p.weight_offset + ulong(r) * p.row_bytes,
                     k + 16 * (tid % 2), 16, p.cols, vals);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Pack K-major 8x8 matrices. Transpose weights on the way in so
        // each SIMD load reads one contiguous matrix at stride eight.
        uint row = tid / 2;
        for (uint j = 0; j < 16; ++j) {
            uint col = (tid % 2) * 16 + j;
            w[(col / 8) * 512 + (row / 8) * 64 + (col % 8) * 8 + row % 8] = vals[j];
        }
        uint ai = (tid % 4) * 256 + (tid / 4) * 8;
        for (uint j = 0; j < 8; ++j) {
            a[ai + j] = t < p.tokens ? x[ulong(t) * p.cols + k + 8 * (tid % 4) + j] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 32; i += 8) {
            simdgroup_float8x8 lhs[2], rhs[4];
            for (uint j = 0; j < 2; ++j) simdgroup_load(lhs[j], a + i * 32 + tt * 8 + j * 64, 8);
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(rhs[j], w + i * 64 + rr * 8 + j * 64, 8);
            for (uint j = 0; j < 8; ++j)
                simdgroup_multiply_accumulate(acc[j], lhs[j / 4], rhs[j % 4], acc[j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 8; ++j)
        simdgroup_store(acc[j], w + (tt + (j / 4) * 8) * 64 + rr + (j % 4) * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64 * 32; i += 128) {
        uint row = r0 + i % 64, token = t0 + i / 64;
        if (row < p.rows && token < p.tokens) {
            float v = w[i];
            if (p.has_bias) v += vectors[p.bias_offset + row];
            y[ulong(token) * p.rows + row] = v;
        }
    }
}
