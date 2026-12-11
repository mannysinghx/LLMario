// rope_inplace: rotates the pairs of every head of every token by the token's position.
//
// One thread per (pair, head, token). `table` holds (cos, sin) per pair for each position,
// computed once on the host in double precision and shared by every backend.

struct RopeParams {
    uint heads;
    uint head_dim;
    uint half_split;  // 0: pairs (2i, 2i+1); 1: pairs (i, i + head_dim/2)
    uint tokens;
};

kernel void rope_inplace(
    constant RopeParams &p [[buffer(0)]],
    device float *v [[buffer(1)]],
    device const float *table [[buffer(2)]],
    device const uint *positions [[buffer(3)]],
    uint3 id [[thread_position_in_grid]])
{
    uint half_dim = p.head_dim / 2u;
    if (id.x >= half_dim || id.y >= p.heads || id.z >= p.tokens) {
        return;
    }
    device float *head = v + (ulong(id.z) * p.heads + id.y) * p.head_dim;
    uint ia = p.half_split != 0u ? id.x : 2u * id.x;
    uint ib = p.half_split != 0u ? id.x + half_dim : 2u * id.x + 1u;
    device const float *cs = table + ulong(positions[id.z]) * p.head_dim + 2u * id.x;
    float a = head[ia];
    float b = head[ib];
    head[ia] = a * cs[0] - b * cs[1];
    head[ib] = a * cs[1] + b * cs[0];
}
