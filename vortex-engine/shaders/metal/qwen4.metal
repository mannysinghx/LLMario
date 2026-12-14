// Qwen4's blocks (stage 7 part D), as the CPU reference computes them (cpu/hyper.rs,
// cpu/delta_net.rs, cpu/ple.rs and cpu/qwen4.rs): the hyper-connection mixes, the gated delta
// net and the n-gram embeddings. The matrix products are fused_dequant_gemv/gemm's, and the
// RMS norms fused_rmsnorm_residual's (with a row of weights per stream).
//
// The recurrent steps (the two convolutions and the delta rule) take the batch's tokens one
// after another, in batch order, which is each sequence's position order; each token reads
// and writes the state of its own slot (`token_slot`), so a token's result depends on its
// sequence alone. The slots live in one buffer, `slot_len` floats each.

// ---- Hyper-connections ----

struct HcParams {
    uint hidden;
    uint streams;
    uint tokens;
    uint width;   // hc_down_finish: values a token has (rank + its injects)
    uint rank;    // hc_down_finish: of them, the first `rank` go to `lo`, with silu
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

// Every value divided by `streams`; the first `rank` of a token's go through silu into `lo`,
// the rest into `inject`. One thread per (value, token).
kernel void hc_down_finish(
    constant HcParams &p [[buffer(0)]],
    device const float *down [[buffer(1)]],
    device float *lo [[buffer(2)]],
    device float *inject [[buffer(3)]],
    uint2 id [[thread_position_in_grid]])
{
    if (id.x >= p.width || id.y >= p.tokens) {
        return;
    }
    float d = down[ulong(id.y) * p.width + id.x] * (1.0f / float(p.streams));
    if (id.x < p.rank) {
        lo[ulong(id.y) * p.rank + id.x] = silu_f(d);
    } else {
        uint injects = p.width - p.rank;
        inject[ulong(id.y) * injects + id.x - p.rank] = d;
    }
}

// The block's input: the mean over the streams of xn * sigmoid(gate), the streams added in
// order and divided at the end. One thread per (element, token).
kernel void hc_mixed(
    constant HcParams &p [[buffer(0)]],
    device const float *xn [[buffer(1)]],
    device const float *gate [[buffer(2)]],
    device float *mixed [[buffer(3)]],
    uint2 id [[thread_position_in_grid]])
{
    if (id.x >= p.hidden || id.y >= p.tokens) {
        return;
    }
    ulong row = ulong(id.y) * p.streams * p.hidden + id.x;
    float m = 0.0f;
    for (uint s = 0; s < p.streams; s++) {
        ulong at = row + ulong(s) * p.hidden;
        m += xn[at] * sigmoid_f(gate[at]);
    }
    mixed[ulong(id.y) * p.hidden + id.x] = m * (1.0f / float(p.streams));
}

// Stream s of the residual gains out * 2 * sigmoid(inject[s]). One thread per (element of the
// streams, token).
kernel void hc_combine(
    constant HcParams &p [[buffer(0)]],
    device float *x [[buffer(1)]],
    device const float *out [[buffer(2)]],
    device const float *inject [[buffer(3)]],
    uint2 id [[thread_position_in_grid]])
{
    uint wide = p.streams * p.hidden;
    if (id.x >= wide || id.y >= p.tokens) {
        return;
    }
    uint s = id.x / p.hidden;
    float w = 2.0f * sigmoid_f(inject[ulong(id.y) * p.streams + s]);
    x[ulong(id.y) * wide + id.x] += out[ulong(id.y) * p.hidden + id.x % p.hidden] * w;
}

// Copies a joined product apart: the first `a` columns of each row of `src` (`width` wide) to
// `dst_a`, the rest to `dst_b`. One thread per (column, token).
kernel void split_columns(
    constant uint3 &p [[buffer(0)]],  // (width, a, tokens)
    device const float *src [[buffer(1)]],
    device float *dst_a [[buffer(2)]],
    device float *dst_b [[buffer(3)]],
    uint2 id [[thread_position_in_grid]])
{
    uint width = p.x;
    uint a = p.y;
    if (id.x >= width || id.y >= p.z) {
        return;
    }
    float v = src[ulong(id.y) * width + id.x];
    if (id.x < a) {
        dst_a[ulong(id.y) * a + id.x] = v;
    } else {
        dst_b[ulong(id.y) * (width - a) + id.x - a] = v;
    }
}

// ---- The gated delta net ----

struct DeltaParams {
    uint k_heads;
    uint v_heads;
    uint head_dim;
    uint taps;          // the convolution's taps per channel
    uint channels;      // the convolution's channels: queries, keys and values
    uint tokens;
    uint slot_len;      // floats of one slot
    uint layer_base;    // floats from a slot's start to this layer's convolution state
    uint conv_len;      // floats of the convolution state (the heads' states follow it)
    uint conv_offset;   // in floats, into the vectors buffer: the taps
    uint dt_offset;     // dt_bias, one per value head
    uint a_offset;      // A, one per value head
    uint norm_offset;   // ssm_norm, one head wide
    float eps;
    uint groups;        // delta_rule: SIMD groups of one threadgroup
    uint _pad;
};

// The causal convolution and silu: one thread per channel, the tokens in turn, each against
// its slot's last `kernel - 1` inputs of the channel, which then move on by one.
kernel void delta_conv(
    constant DeltaParams &p [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device float *state [[buffer(2)]],
    device const uint *token_slot [[buffer(3)]],
    device const float *vectors [[buffer(4)]],
    device float *conv_out [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.channels) {
        return;
    }
    uint hist = p.taps - 1u;
    device const float *w = vectors + p.conv_offset + ulong(c) * p.taps;
    for (uint i = 0; i < p.tokens; i++) {
        device float *past = state + ulong(token_slot[i]) * p.slot_len + p.layer_base
            + ulong(c) * hist;
        float x = qkv[ulong(i) * p.channels + c];
        float sum = 0.0f;
        for (uint k = 0; k < hist; k++) {
            sum += past[k] * w[k];
        }
        sum += x * w[hist];
        conv_out[ulong(i) * p.channels + c] = silu_f(sum);
        for (uint k = 0; k + 1u < hist; k++) {
            past[k] = past[k + 1u];
        }
        if (hist > 0u) {
            past[hist - 1u] = x;
        }
    }
}

// L2 norms of the query and key heads, in place: one thread per (head, token).
kernel void delta_l2(
    constant DeltaParams &p [[buffer(0)]],
    device float *conv_out [[buffer(1)]],
    uint2 id [[thread_position_in_grid]])
{
    if (id.x >= 2u * p.k_heads || id.y >= p.tokens) {
        return;
    }
    device float *head = conv_out + ulong(id.y) * p.channels + ulong(id.x) * p.head_dim;
    float sum = 0.0f;
    for (uint i = 0; i < p.head_dim; i++) {
        sum += head[i] * head[i];
    }
    float scale = 1.0f / sqrt(sum + p.eps);
    for (uint i = 0; i < p.head_dim; i++) {
        head[i] *= scale;
    }
}

// The gated delta rule and the gated output norm: one threadgroup per value head, a thread
// per row j of the head's state as stored (column j of S), the tokens in turn. Thread j keeps
// its row to itself: it decays it, works out delta_j = (v_j - row . k) * beta, adds
// delta_j * k, and its output o_j = row . q / sqrt(head_dim); the threads then share the sum
// of the squares for the RMS norm.
kernel void delta_rule(
    constant DeltaParams &p [[buffer(0)]],
    device const float *conv_out [[buffer(1)]],
    device const float *z [[buffer(2)]],
    device const float *beta [[buffer(3)]],
    device const float *alpha [[buffer(4)]],
    device float *state [[buffer(5)]],
    device const uint *token_slot [[buffer(6)]],
    device const float *vectors [[buffer(7)]],
    device float *out [[buffer(8)]],
    uint h [[threadgroup_position_in_grid]],
    ushort j [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sums[32];
    uint hd = p.head_dim;
    uint kh = h % p.k_heads;
    uint value_dim = p.v_heads * hd;
    bool live = j < hd;
    uint jj = live ? uint(j) : 0u;
    float dt = vectors[p.dt_offset + h];
    float a = vectors[p.a_offset + h];
    float w_norm = vectors[p.norm_offset + jj];
    float out_scale = 1.0f / sqrt(float(hd));
    for (uint i = 0; i < p.tokens; i++) {
        device const float *row_in = conv_out + ulong(i) * p.channels;
        device const float *q = row_in + kh * hd;
        device const float *k = row_in + p.k_heads * hd + kh * hd;
        device const float *v = row_in + 2u * p.k_heads * hd + h * hd;
        float b = sigmoid_f(beta[ulong(i) * p.v_heads + h]);
        float x = alpha[ulong(i) * p.v_heads + h] + dt;
        float soft = x > 20.0f ? x : log(1.0f + exp(x));
        float decay = exp(soft * a);
        device float *s = state + ulong(token_slot[i]) * p.slot_len + p.layer_base
            + p.conv_len + (ulong(h) * hd + jj) * hd;
        float o = 0.0f;
        if (live) {
            float dot_k = 0.0f;
            for (uint c = 0; c < hd; c++) {
                float sv = s[c] * decay;
                s[c] = sv;
                dot_k = fma(sv, k[c], dot_k);
            }
            float delta = (v[jj] - dot_k) * b;
            float dot_q = 0.0f;
            for (uint c = 0; c < hd; c++) {
                float sv = fma(delta, k[c], s[c]);
                s[c] = sv;
                dot_q = fma(sv, q[c], dot_q);
            }
            o = dot_q * out_scale;
        }
        float sq = simd_sum(o * o);
        if (lane == 0) {
            sums[simd_group] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = simd_sum(lane < p.groups ? sums[min(uint(lane), p.groups - 1u)] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            float scale = 1.0f / sqrt(total / float(hd) + p.eps);
            ulong at = ulong(i) * value_dim + h * hd + jj;
            out[at] = o * scale * w_norm * sigmoid_f(z[at]);
        }
    }
}

// ---- The n-gram embeddings ----

struct PleParams {
    uint hidden;
    uint streams;
    uint tokens;
    uint taps;          // the convolution's taps per channel
    uint dilation;      // the n-gram size
    uint slot_len;      // floats of one slot
    uint hist_base;     // floats from a slot's start to the convolution's history
    uint conv_offset;   // in floats, into the vectors buffer: the taps
    uint groups;        // ple_gate: SIMD groups of one threadgroup
    uint threads;       // ple_gate: threads of one threadgroup
    uint _pad0;
    uint _pad1;
};

// Stream s's gate, sigmoid(sign(d) sqrt(max(|d|, 1e-6))) with d = key_s . query_s /
// sqrt(hidden), and gated_s = value * gate. One threadgroup per (stream, token).
kernel void ple_gate(
    constant PleParams &p [[buffer(0)]],
    device const float *key [[buffer(1)]],
    device const float *query [[buffer(2)]],
    device const float *value [[buffer(3)]],
    device float *gated [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_id [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sums[32];
    uint s = group.x;
    uint token = group.y;
    ulong row = (ulong(token) * p.streams + s) * p.hidden;
    float sum = 0.0f;
    for (uint i = thread_id; i < p.hidden; i += p.threads) {
        sum = fma(key[row + i], query[row + i], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        sums[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float d = simd_sum(lane < p.groups ? sums[min(uint(lane), p.groups - 1u)] : 0.0f)
        * (1.0f / sqrt(float(p.hidden)));
    float sign = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
    float gate = sigmoid_f(sign * sqrt(max(fabs(d), 1e-6f)));
    device const float *v = value + ulong(token) * p.hidden;
    for (uint i = thread_id; i < p.hidden; i += p.threads) {
        gated[row + i] = v[i] * gate;
    }
}

// The causal depthwise convolution, dilated by the n-gram size, then silu; the residual gains
// gated + the convolution. One thread per channel, the tokens in turn, against the slot's
// history of the channel, which then moves on by one.
kernel void ple_conv(
    constant PleParams &p [[buffer(0)]],
    device const float *normalized [[buffer(1)]],
    device const float *gated [[buffer(2)]],
    device float *x [[buffer(3)]],
    device float *state [[buffer(4)]],
    device const uint *token_slot [[buffer(5)]],
    device const float *vectors [[buffer(6)]],
    uint c [[thread_position_in_grid]])
{
    uint wide = p.streams * p.hidden;
    if (c >= wide) {
        return;
    }
    uint hist = (p.taps - 1u) * p.dilation;
    device const float *w = vectors + p.conv_offset + ulong(c) * p.taps;
    for (uint i = 0; i < p.tokens; i++) {
        device float *past = state + ulong(token_slot[i]) * p.slot_len + p.hist_base
            + ulong(c) * hist;
        ulong at = ulong(i) * wide + c;
        float xc = normalized[at];
        float sum = 0.0f;
        for (uint k = 0; k + 1u < p.taps; k++) {
            sum += w[k] * past[k * p.dilation];
        }
        sum += w[p.taps - 1u] * xc;
        x[at] += gated[at] + silu_f(sum);
        for (uint k = 0; k + 1u < hist; k++) {
            past[k] = past[k + 1u];
        }
        if (hist > 0u) {
            past[hist - 1u] = xc;
        }
    }
}
