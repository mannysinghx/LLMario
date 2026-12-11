// fused_rmsnorm_residual: `x += delta` (when there is one), then `n = x / sqrt(mean(x^2) + eps) * weight`.
//
// One threadgroup of `width` threads (one SIMD group) per token. Thread i takes the elements
// i, i + width, ...; the sum of squares is reduced across the group.

struct NormParams {
    uint hidden;
    uint src_first;      // first token row of x (and delta) to read
    uint dst_first;      // first token row of n to write
    uint has_delta;
    uint width;
    uint weight_offset;  // in floats, into the vectors buffer
    float eps;
    uint _pad;
};

kernel void fused_rmsnorm_residual(
    constant NormParams &p [[buffer(0)]],
    device float *x [[buffer(1)]],
    device const float *delta [[buffer(2)]],
    device float *n [[buffer(3)]],
    device const float *vectors [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    ulong src = ulong(p.src_first + group.x) * p.hidden;
    device float *xr = x + src;
    device const float *dr = delta + src;
    float sum = 0.0f;
    for (uint i = lane; i < p.hidden; i += p.width) {
        float v = xr[i];
        if (p.has_delta != 0u) {
            v += dr[i];
            xr[i] = v;
        }
        sum += v * v;
    }
    float total = simd_sum(sum);
    float scale = 1.0f / sqrt(total / float(p.hidden) + p.eps);
    device float *nr = n + ulong(p.dst_first + group.x) * p.hidden;
    device const float *w = vectors + p.weight_offset;
    for (uint i = lane; i < p.hidden; i += p.width) {
        nr[i] = xr[i] * scale * w[i];
    }
}
