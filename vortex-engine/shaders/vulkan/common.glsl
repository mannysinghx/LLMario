// vortex-engine Vulkan kernels: shared helpers.
//
// Every kernel reproduces the arithmetic of the CPU reference backend
// (crates/engine-backend/src/cpu). Nothing here needs an optional device feature: no 8-, 16- or
// 64-bit shader types, and no subgroup operations. Model weights and the KV pool are read as
// arrays of 32-bit words and taken apart with shifts. Half floats are converted in integer
// arithmetic, or by the device where the backend has found its conversion exact, so the
// result does not depend on how a device rounds.

// A half float from its 16 bits: exact for every input, subnormals included (the scale of a
// K-quant super-block is very often a subnormal half).
float half_bits_to_float(uint h) {
    uint sign = (h & 0x8000u) << 16;
    uint exponent = (h >> 10) & 0x1Fu;
    uint mantissa = h & 0x3FFu;
    if (exponent == 0u) {
        // Zero or subnormal: mantissa * 2^-24, exact in a float.
        return uintBitsToFloat(sign | floatBitsToUint(float(mantissa) * 5.9604644775390625e-8));
    }
    if (exponent == 31u) {
        return uintBitsToFloat(sign | 0x7F800000u | (mantissa << 13));
    }
    return uintBitsToFloat(sign | ((exponent + 112u) << 23) | (mantissa << 13));
}

// Whether the kernels may leave half floats to the device (unpackHalf2x16). The backend sets it
// when it builds a kernel: true only if the device converted every one of the 65,536 halves
// exactly when the backend started (half_selftest.comp). Both ways give the same floats.
layout(constant_id = 1) const bool NATIVE_HALF = false;

// A half float from its 16 bits (the upper 16 of h must be zero).
float half_to_float(uint h) {
    if (NATIVE_HALF) {
        return unpackHalf2x16(h).x;
    }
    return half_bits_to_float(h);
}

// The two half floats of a word, the lower 16 bits first.
vec2 halves_to_floats(uint word) {
    if (NATIVE_HALF) {
        return unpackHalf2x16(word);
    }
    return vec2(half_bits_to_float(word & 0xFFFFu), half_bits_to_float(word >> 16));
}

// The half float nearest to x, ties to even, as its 16 bits. The same steps as `f32_to_f16` in
// crates/engine-backend/src/f16.rs.
uint float_to_half_bits(float x) {
    uint bits = floatBitsToUint(x);
    uint sign = (bits >> 16) & 0x8000u;
    int exponent = int((bits >> 23) & 0xFFu);
    uint mantissa = bits & 0x007FFFFFu;
    if (exponent == 255) {
        return sign | 0x7C00u | (mantissa == 0u ? 0u : (0x200u | (mantissa >> 13)));
    }
    int e = exponent - 112;
    if (e >= 31) {
        return sign | 0x7C00u;
    }
    if (e <= 0) {
        if (e < -10) {
            return sign;
        }
        uint m = mantissa | 0x00800000u;
        uint shift = uint(14 - e);
        uint rest = m & ((1u << shift) - 1u);
        uint halfway = 1u << (shift - 1u);
        uint r = m >> shift;
        if (rest > halfway || (rest == halfway && (r & 1u) == 1u)) {
            r += 1u;
        }
        return sign | r;
    }
    uint h = (uint(e) << 10) | (mantissa >> 13);
    uint rest = mantissa & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u) == 1u)) {
        h += 1u;
    }
    return sign | h;
}
