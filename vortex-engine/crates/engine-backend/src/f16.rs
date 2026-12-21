//! IEEE 754 binary16 ("half") conversion, written out because stable Rust has no `f16` type and
//! the workspace's approved crates include none for it.
//!
//! KV blocks store keys and values as half floats by default, so every backend's results depend
//! on these two functions agreeing with the hardware conversions the GPU kernels use. The tests
//! check all 65,536 half values one way and the rounding rule (to nearest, ties to even) the
//! other way against a search over the neighbouring half values.

/// The value of the half float with bit pattern `bits`. Exact: every half is an `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let man = u32::from(bits & 0x3FF);
    let magnitude = match exp {
        // Zero and subnormals: man * 2^-24, exactly representable.
        0 => (man as f32 * (1.0 / 16_777_216.0)).to_bits(),
        31 => 0x7F80_0000 | (man << 13),
        _ => ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// The half float nearest to `x` (ties to even), as its bit pattern. Values too large for a half
/// become infinity; NaN stays NaN.
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x007F_FFFF;
    if exp == 255 {
        // Infinity, or NaN (kept a NaN: the top mantissa bit is forced on).
        let payload = if man == 0 {
            0
        } else {
            0x200 | (man >> 13) as u16
        };
        return sign | 0x7C00 | payload;
    }
    // The half's biased exponent, were the value normal there.
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        // Subnormal in half precision, or too small for it. Below 2^-25 everything rounds to 0.
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let rem = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let mut r = m >> shift;
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    // A carry out of the mantissa moves into the exponent, and from the largest exponent into
    // the infinity pattern, which is what rounding up requires in both cases.
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

/// Converts `src` half floats (little-endian bytes) to `dst`.
///
/// # Panics
/// If `src` is not exactly two bytes per element of `dst`.
#[inline]
pub fn f16_bytes_to_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len() * 2);
    for (pair, out) in src.chunks_exact(2).zip(dst) {
        *out = f16_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
    }
}

/// Converts `src` to half floats, written to `dst` as little-endian bytes.
///
/// # Panics
/// If `dst` is not exactly two bytes per element of `src`.
#[inline]
pub fn f32_to_f16_bytes(src: &[f32], dst: &mut [u8]) {
    assert_eq!(dst.len(), src.len() * 2);
    for (x, pair) in src.iter().zip(dst.chunks_exact_mut(2)) {
        pair.copy_from_slice(&f32_to_f16(*x).to_le_bytes());
    }
}

/// The first half float whose conversion in `floats` (the bits of a float for each of the
/// 65,536 halves, in order) is not the exact one: the half, what it was converted to, and what
/// it is. Any NaN stands for any other.
pub(crate) fn first_wrong_half(floats: &[u32]) -> Option<(u16, f32, f32)> {
    (0..=u16::MAX).zip(floats).find_map(|(h, &bits)| {
        let (got, want) = (f32::from_bits(bits), f16_to_f32(h));
        let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
        (!same).then_some((h, got, want))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of a finite half, computed from its fields in `f64` without the code under test.
    fn value(bits: u16) -> f64 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = i32::from((bits >> 10) & 0x1F);
        let man = f64::from(bits & 0x3FF);
        match exp {
            0 => sign * man * 2f64.powi(-24),
            31 => unreachable!("not finite"),
            _ => sign * (1.0 + man / 1024.0) * 2f64.powi(exp - 15),
        }
    }

    #[test]
    fn every_half_converts_exactly_and_back() {
        for bits in 0..=u16::MAX {
            let x = f16_to_f32(bits);
            let exp = (bits >> 10) & 0x1F;
            if exp == 31 {
                if bits & 0x3FF == 0 {
                    assert!(x.is_infinite() && x.is_sign_negative() == (bits & 0x8000 != 0));
                } else {
                    assert!(x.is_nan(), "{bits:#06x}");
                }
            } else {
                assert_eq!(f64::from(x), value(bits), "{bits:#06x}");
                assert_eq!(x.is_sign_negative(), bits & 0x8000 != 0, "{bits:#06x}");
            }
            if !x.is_nan() {
                assert_eq!(f32_to_f16(x), bits, "{bits:#06x}");
            } else {
                assert_eq!(f32_to_f16(x) & 0x7C00, 0x7C00);
                assert_ne!(f32_to_f16(x) & 0x3FF, 0);
            }
        }
    }

    /// The nearest half to `x`, found by comparing distances to every candidate around it.
    fn nearest(x: f32) -> u16 {
        let xa = f64::from(x.abs());
        let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
        // 65520 = the midpoint between the largest half (65504) and 2^16; it ties to "even",
        // which is infinity.
        if xa >= 65520.0 {
            return sign | 0x7C00;
        }
        // The positive finite halves are ordered like their bit patterns: binary search.
        let (mut lo, mut hi) = (0u16, 0x7BFFu16);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if value(mid) <= xa {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (dl, dh) = (xa - value(lo), value(hi) - xa);
        let pick = if dl < dh || (dl == dh && lo & 1 == 0) {
            lo
        } else {
            hi
        };
        sign | pick
    }

    #[test]
    fn rounding_is_to_nearest_with_ties_to_even() {
        // Every midpoint between adjacent halves, and the floats just beside it.
        for bits in 0..0x7BFFu16 {
            let mid = ((value(bits) + value(bits + 1)) / 2.0) as f32;
            for x in [
                mid,
                f32::from_bits(mid.to_bits() - 1),
                f32::from_bits(mid.to_bits() + 1),
            ] {
                assert_eq!(f32_to_f16(x), nearest(x), "{x:e}");
                assert_eq!(f32_to_f16(-x), nearest(-x), "{x:e}");
            }
        }
        // Around the overflow threshold, tiny values, and a pseudo-random sweep of bit patterns.
        for x in [
            65504.0f32,
            65519.99,
            65520.0,
            65520.01,
            1e9,
            2.0f32.powi(-24),
            2.0f32.powi(-25),
            2.0f32.powi(-25) * 1.000001,
            2.0f32.powi(-26),
            1e-30,
            f32::MIN_POSITIVE,
            1e-45,
            0.0,
        ] {
            assert_eq!(f32_to_f16(x), nearest(x), "{x:e}");
            assert_eq!(f32_to_f16(-x), nearest(-x), "{x:e}");
        }
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..2_000_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let x = f32::from_bits(state as u32);
            if x.is_finite() {
                assert_eq!(f32_to_f16(x), nearest(x), "{x:e}");
            }
        }
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn slices_convert_element_by_element() {
        let xs = [0.0f32, 1.0, -2.5, 0.333, 1e-6, 70000.0];
        let mut bytes = [0u8; 12];
        f32_to_f16_bytes(&xs, &mut bytes);
        let mut back = [0.0f32; 6];
        f16_bytes_to_f32(&bytes, &mut back);
        for (x, y) in xs.iter().zip(back) {
            assert_eq!(y, f16_to_f32(f32_to_f16(*x)));
        }
        assert_eq!(back[1], 1.0);
        assert_eq!(back[2], -2.5);
        assert!(back[5].is_infinite());
    }

    #[test]
    fn a_wrong_half_conversion_is_found() {
        let exact: Vec<u32> = (0..=u16::MAX).map(|h| f16_to_f32(h).to_bits()).collect();
        assert_eq!(first_wrong_half(&exact), None);
        // A GPU that flushes subnormal halves to zero: 0x0001 is the first it gets wrong.
        let flushed: Vec<u32> = (0..=u16::MAX)
            .map(|h| {
                if h & 0x7C00 == 0 {
                    0
                } else {
                    f16_to_f32(h).to_bits()
                }
            })
            .collect();
        let (h, got, want) = first_wrong_half(&flushed).unwrap();
        assert_eq!((h, got), (0x0001, 0.0));
        assert_eq!(want, f16_to_f32(1));
        // Negative zero is not zero, and one NaN is as good as another.
        let mut signless = exact.clone();
        signless[0x8000] = 0;
        assert_eq!(first_wrong_half(&signless).map(|w| w.0), Some(0x8000));
        let mut other_nan = exact.clone();
        other_nan[0x7C01] = f32::NAN.to_bits() | 5;
        assert_eq!(first_wrong_half(&other_nan), None);
        // One wrong in the last place, at the very end.
        let mut last = exact;
        last[0xFBFF] ^= 1;
        assert_eq!(first_wrong_half(&last).map(|w| w.0), Some(0xFBFF));
    }
}
