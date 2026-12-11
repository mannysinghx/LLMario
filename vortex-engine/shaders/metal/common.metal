// vortex-engine Metal kernels. The files of this directory are joined in the order
// common, rmsnorm, rope, dequant, fused_dequant_gemv, fused_dequant_gemm, paged_attention,
// misc and compiled at start-up
// as one library; a kernel that fails to compile is an error, never a quiet change of backend.
//
// Every kernel reproduces the arithmetic of the CPU reference backend
// (crates/engine-backend/src/cpu), in a different order of summation. The parameter structs
// mirror `#[repr(C)]` structs of the same names in crates/engine-backend/src/metal.

#include <metal_stdlib>
using namespace metal;

// Little-endian loads from bytes at any alignment: tensors in a model file are not always
// aligned for their element type.
static inline uint ld_u16(device const uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8);
}

static inline uint ld_u32(device const uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

// A half float from its 16 bits, in integer arithmetic: exact for every input, subnormals
// included (the scale of a K-quant super-block is very often a subnormal half).
static inline float half_bits_to_float(uint h) {
    uint sign = (h & 0x8000u) << 16;
    uint exponent = (h >> 10) & 0x1Fu;
    uint mantissa = h & 0x3FFu;
    if (exponent == 0u) {
        // Zero or subnormal: mantissa * 2^-24, exact in a float.
        return as_type<float>(sign | as_type<uint>(float(mantissa) * 0x1p-24f));
    }
    if (exponent == 31u) {
        return as_type<float>(sign | 0x7F800000u | (mantissa << 13));
    }
    return as_type<float>(sign | ((exponent + 112u) << 23) | (mantissa << 13));
}

static inline float ld_f16(device const uchar *p) {
    return half_bits_to_float(ld_u16(p));
}

static inline float ld_bf16(device const uchar *p) {
    return as_type<float>(ld_u16(p) << 16);
}

static inline float ld_f32(device const uchar *p) {
    return as_type<float>(ld_u32(p));
}
