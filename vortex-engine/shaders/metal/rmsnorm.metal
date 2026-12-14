// fused_rmsnorm_residual: `x += delta` (when there is one), then `n = x / sqrt(mean(x^2) + eps) * weight`.
//
// One threadgroup of `threads` threads per token: the hidden size rounded up to whole SIMD
// groups, where the device allows a threadgroup that large, so that a thread has one element.
// Thread i takes the elements i, i + threads, ...; the sum of squares is reduced across each
// SIMD group and then across the SIMD groups' sums. The order of that sum depends on the
// hidden size and the device and on nothing else in the batch.

// SIMD groups in a threadgroup, at most: their sums are reduced by one SIMD group.
#define NORM_GROUPS 32

struct NormParams {
    uint hidden;
    uint src_first;      // first token row of x (and delta) to read
    uint dst_first;      // first token row of n to write
    uint has_delta;
    uint threads;        // threads of one threadgroup
    uint weight_offset;  // in floats, into the vectors buffer
    float eps;
    uint groups;         // SIMD groups of one threadgroup, at most NORM_GROUPS
    // Rows of weights, used in turn: row r of a call takes the weights at weight_offset +
    // (r % weight_rows) * hidden. 1 for one row of weights; Qwen4's streams have one each.
    uint weight_rows;
};

kernel void fused_rmsnorm_residual(
    constant NormParams &p [[buffer(0)]],
    device float *x [[buffer(1)]],
    device const float *delta [[buffer(2)]],
    device float *n [[buffer(3)]],
    device const float *vectors [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_id [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sums[NORM_GROUPS];
    ulong src = ulong(p.src_first + group.x) * p.hidden;
    device float *xr = x + src;
    device const float *dr = delta + src;
    float sum = 0.0f;
    for (uint i = thread_id; i < p.hidden; i += p.threads) {
        float v = xr[i];
        if (p.has_delta != 0u) {
            v += dr[i];
            xr[i] = v;
        }
        sum += v * v;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        sums[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane < p.groups ? sums[min(uint(lane), p.groups - 1u)] : 0.0f);
    float scale = 1.0f / sqrt(total / float(p.hidden) + p.eps);
    device float *nr = n + ulong(p.dst_first + group.x) * p.hidden;
    device const float *w = vectors + p.weight_offset + (group.x % p.weight_rows) * p.hidden;
    for (uint i = thread_id; i < p.hidden; i += p.threads) {
        nr[i] = xr[i] * scale * w[i];
    }
}
