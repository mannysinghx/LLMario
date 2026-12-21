// Test only (stage 8): the stage 7 `moe_shared_gate`, one thread per token, kept as the
// reference the SIMD-group kernel in shaders/metal/moe.metal must match bit for bit. The test
// compiles it in place of that kernel (`Gpu::with_source`); the backend never runs it.

kernel void moe_shared_gate(
    constant MoeParams &p [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *vectors [[buffer(2)]],
    device float *gates [[buffer(3)]],
    uint id [[thread_position_in_grid]])
{
    if (id >= p.tokens) {
        return;
    }
    device const float *xt = x + ulong(id) * p.hidden;
    device const float *g = vectors + p.shared_gate_offset;
    float dot = 0.0f;
    for (uint i = 0; i < p.hidden; i++) {
        dot = fma(g[i], xt[i], dot);
    }
    gates[id] = 1.0f / (1.0f + exp(-dot));
}
