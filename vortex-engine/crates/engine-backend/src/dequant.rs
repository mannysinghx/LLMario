//! Scalar de-quantisers: the ground truth for every weight format the backends execute.
//!
//! Ported by copying from this repository's existing engine (`crates/engine/core/src/dequant.rs`,
//! Apache-2.0), which transcribed them from ggml's `dequantize_row_*` and gguf-py's
//! `dequantize_blocks` (both MIT). Only the formats the backends run are kept; half floats go
//! through this crate's own conversion instead of the `half` crate. Block layouts are those of
//! `ggml-common.h`; every scale is a little-endian half float.
//!
//! The GPU kernels decode the same formats inside their matrix-vector products. They are tested
//! against this module, and this module against hand-computed blocks (below) and, through whole
//! models, against llama.cpp.

use crate::f16::f16_to_f32;
use engine_core::{EngineError, Result};
use engine_weights::Dtype;

/// The weight formats every backend multiplies: the Metal and Vulkan kernels exist for these.
/// A GPU backend refuses a model with a matrix in any other format, naming it, when it is
/// built. A format joins this list once the Metal and Vulkan kernels run it (stage 7 of
/// docs/MODEL_SUPPORT_PLAN.md for Q5_K and IQ4_NL).
pub const SUPPORTED_WEIGHT_DTYPES: [Dtype; 8] = [
    Dtype::F32,
    Dtype::F16,
    Dtype::BF16,
    Dtype::Q4_0,
    Dtype::Q5_0,
    Dtype::Q8_0,
    Dtype::Q4_K,
    Dtype::Q6_K,
];

/// The weight formats [`dequantize_row`] decodes: those of [`SUPPORTED_WEIGHT_DTYPES`], and
/// Q5_K and IQ4_NL. A model may have matrices in any of these: the CPU backend decodes every
/// weight row before it multiplies, so it runs them all, and an embedding table is looked up
/// row by row with [`dequantize_row`] on every backend. Anything else is refused when a model
/// is opened.
pub const DECODED_WEIGHT_DTYPES: [Dtype; 10] = [
    Dtype::F32,
    Dtype::F16,
    Dtype::BF16,
    Dtype::Q4_0,
    Dtype::Q5_0,
    Dtype::Q8_0,
    Dtype::Q4_K,
    Dtype::Q5_K,
    Dtype::Q6_K,
    Dtype::IQ4_NL,
];

/// Formats the Metal backend also multiplies, beyond [`SUPPORTED_WEIGHT_DTYPES`]: those whose
/// Metal kernels came first (stage 7 of docs/MODEL_SUPPORT_PLAN.md; Vulkan follows in its
/// part F).
pub const METAL_EXTRA_WEIGHT_DTYPES: [Dtype; 1] = [Dtype::Q5_K];

/// Whether the Metal backend multiplies matrices of `dtype`.
pub fn weight_dtype_on_metal(dtype: Dtype) -> bool {
    weight_dtype_supported(dtype) || METAL_EXTRA_WEIGHT_DTYPES.contains(&dtype)
}

/// Whether every backend multiplies matrices of `dtype`.
pub fn weight_dtype_supported(dtype: Dtype) -> bool {
    SUPPORTED_WEIGHT_DTYPES.contains(&dtype)
}

/// Whether [`dequantize_row`] decodes `dtype`, so a model may have matrices in it (the CPU
/// backend runs them).
pub fn weight_dtype_decoded(dtype: Dtype) -> bool {
    DECODED_WEIGHT_DTYPES.contains(&dtype)
}

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

/// Unpacks the 6-bit scale and minimum of sub-block `j` of a Q4_K super-block.
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// The 16 values an IQ4_NL code stands for (`kvalues_iq4nl`, llama.cpp `ggml-common.h`).
const IQ4_NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Decodes `dst.len()` elements (a whole number of blocks) of `dtype` from `src`.
pub fn dequantize_row(dtype: Dtype, src: &[u8], dst: &mut [f32]) -> Result<()> {
    let layout = dtype.layout();
    let (be, bb) = (layout.block_elems as usize, layout.block_bytes as usize);
    let n = dst.len();
    if n % be != 0 {
        return Err(EngineError::Config(format!(
            "{n} elements is not a whole number of {dtype} blocks ({be} elements each)"
        )));
    }
    if src.len() != n / be * bb {
        return Err(EngineError::Config(format!(
            "{n} elements of {dtype} need {} bytes, got {}",
            n / be * bb,
            src.len()
        )));
    }
    match dtype {
        Dtype::F32 => {
            for (y, b) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *y = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        Dtype::F16 => {
            for (y, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *y = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            }
        }
        Dtype::BF16 => {
            for (y, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *y = f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
            }
        }
        Dtype::Q4_0 => {
            // d, qs[16]
            for (y, blk) in dst.chunks_exact_mut(32).zip(src.chunks_exact(bb)) {
                let d = f16_at(blk, 0);
                let qs = &blk[2..18];
                for j in 0..16 {
                    y[j] = (i32::from(qs[j] & 0xF) - 8) as f32 * d;
                    y[j + 16] = (i32::from(qs[j] >> 4) - 8) as f32 * d;
                }
            }
        }
        Dtype::Q5_0 => {
            // d, qh (u32), qs[16]
            for (y, blk) in dst.chunks_exact_mut(32).zip(src.chunks_exact(bb)) {
                let d = f16_at(blk, 0);
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let x0 = (u32::from(qs[j] & 0xF) | xh0) as i32 - 16;
                    let x1 = (u32::from(qs[j] >> 4) | xh1) as i32 - 16;
                    y[j] = x0 as f32 * d;
                    y[j + 16] = x1 as f32 * d;
                }
            }
        }
        Dtype::Q8_0 => {
            // d, qs[32] (i8)
            for (y, blk) in dst.chunks_exact_mut(32).zip(src.chunks_exact(bb)) {
                let d = f16_at(blk, 0);
                for j in 0..32 {
                    y[j] = f32::from(blk[2 + j] as i8) * d;
                }
            }
        }
        Dtype::Q4_K => {
            // d, dmin, scales[12], qs[128]
            for (y, blk) in dst.chunks_exact_mut(256).zip(src.chunks_exact(bb)) {
                let d = f16_at(blk, 0);
                let dmin = f16_at(blk, 2);
                let sc = &blk[4..16];
                let qs = &blk[16..144];
                for s in 0..8 {
                    let (scale, min) = get_scale_min_k4(s, sc);
                    let dl = d * f32::from(scale);
                    let ml = dmin * f32::from(min);
                    let chunk = s / 2;
                    let shift = 4 * (s % 2);
                    for l in 0..32 {
                        let q = (qs[chunk * 32 + l] >> shift) & 0xF;
                        y[s * 32 + l] = dl * f32::from(q) - ml;
                    }
                }
            }
        }
        Dtype::Q5_K => {
            // d, dmin, scales[12], qh[32], qs[128]: Q4_K's layout with a fifth bit per element.
            // Sub-block s takes the low nibbles (s even) or high nibbles (s odd) of
            // qs[32 * (s / 2)..], and bit s of qh[l] for its element l.
            for (y, blk) in dst.chunks_exact_mut(256).zip(src.chunks_exact(bb)) {
                let d = f16_at(blk, 0);
                let dmin = f16_at(blk, 2);
                let sc = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                for s in 0..8 {
                    let (scale, min) = get_scale_min_k4(s, sc);
                    let dl = d * f32::from(scale);
                    let ml = dmin * f32::from(min);
                    let chunk = s / 2;
                    let shift = 4 * (s % 2);
                    for l in 0..32 {
                        let low = (qs[chunk * 32 + l] >> shift) & 0xF;
                        let high = ((qh[l] >> s) & 1) << 4;
                        y[s * 32 + l] = dl * f32::from(low | high) - ml;
                    }
                }
            }
        }
        Dtype::IQ4_NL => {
            // d, qs[16]: element j < 16 is the low nibble of qs[j], element j + 16 the high one;
            // a nibble indexes the non-linear table.
            for (y, blk) in dst.chunks_exact_mut(32).zip(src.chunks_exact(bb)) {
                let d = f16_at(blk, 0);
                let qs = &blk[2..18];
                for j in 0..16 {
                    y[j] = d * f32::from(IQ4_NL_VALUES[usize::from(qs[j] & 0xF)]);
                    y[j + 16] = d * f32::from(IQ4_NL_VALUES[usize::from(qs[j] >> 4)]);
                }
            }
        }
        Dtype::Q6_K => {
            // ql[128], qh[64], scales[16] (i8), d
            for (y, blk) in dst.chunks_exact_mut(256).zip(src.chunks_exact(bb)) {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_at(blk, 208);
                for h in 0..2 {
                    let qlh = &ql[h * 64..h * 64 + 64];
                    let qhh = &qh[h * 32..h * 32 + 32];
                    let s = &sc[h * 8..h * 8 + 8];
                    let base = h * 128;
                    for l in 0..32 {
                        let q1 = i32::from((qlh[l] & 0xF) | ((qhh[l] & 3) << 4)) - 32;
                        let q2 = i32::from((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                        let q3 = i32::from((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
                        let q4 = i32::from((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
                        let is = l / 16;
                        y[base + l] = d * f32::from(s[is] as i8) * q1 as f32;
                        y[base + l + 32] = d * f32::from(s[is + 2] as i8) * q2 as f32;
                        y[base + l + 64] = d * f32::from(s[is + 4] as i8) * q3 as f32;
                        y[base + l + 96] = d * f32::from(s[is + 6] as i8) * q4 as f32;
                    }
                }
            }
        }
        other => {
            return Err(EngineError::Unsupported(format!(
                "weight format {other} (decoded: f32, f16, bf16, q4_0, q5_0, q8_0, q4_K, q5_K, \
                 q6_K, iq4_nl)"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16::f32_to_f16;

    fn half(x: f32) -> [u8; 2] {
        f32_to_f16(x).to_le_bytes()
    }

    fn decode(dtype: Dtype, src: &[u8]) -> Vec<f32> {
        let layout = dtype.layout();
        let n = src.len() / layout.block_bytes as usize * layout.block_elems as usize;
        let mut out = vec![0.0; n];
        dequantize_row(dtype, src, &mut out).unwrap();
        out
    }

    #[test]
    fn plain_types() {
        let mut src = Vec::new();
        for x in [1.5f32, -0.25, 3.0e-3] {
            src.extend_from_slice(&x.to_le_bytes());
        }
        assert_eq!(decode(Dtype::F32, &src), [1.5, -0.25, 3.0e-3]);
        let src: Vec<u8> = [1.5f32, -0.25, 1024.0]
            .iter()
            .flat_map(|x| half(*x))
            .collect();
        assert_eq!(decode(Dtype::F16, &src), [1.5, -0.25, 1024.0]);
        // bf16 is the top half of the f32 pattern.
        let src: Vec<u8> = [1.5f32, -0.25, 1024.0]
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        assert_eq!(decode(Dtype::BF16, &src), [1.5, -0.25, 1024.0]);
    }

    /// Each block is built field by field from chosen integer codes, and the expected values
    /// are computed from the definition of the format, not from the decoder.
    #[test]
    fn q4_0_q5_0_and_q8_0_blocks() {
        let d = 0.5f32;
        // Q4_0: element j has code j % 16; element j + 16 has code (j * 3 + 1) % 16.
        let mut blk = half(d).to_vec();
        for j in 0..16u8 {
            blk.push((j % 16) | (((j * 3 + 1) % 16) << 4));
        }
        let got = decode(Dtype::Q4_0, &blk);
        for j in 0..16 {
            assert_eq!(got[j], (j as i32 % 16 - 8) as f32 * d);
            assert_eq!(got[j + 16], ((j as i32 * 3 + 1) % 16 - 8) as f32 * d);
        }

        // Q5_0: 5-bit codes; the fifth bit of element i is bit i of qh.
        let codes: Vec<u32> = (0..32).map(|i| (i * 7 + 3) % 32).collect();
        let mut qh = 0u32;
        let mut qs = [0u8; 16];
        for (i, &c) in codes.iter().enumerate() {
            qh |= (c >> 4) << i;
            if i < 16 {
                qs[i] |= (c & 0xF) as u8;
            } else {
                qs[i - 16] |= ((c & 0xF) as u8) << 4;
            }
        }
        let mut blk = half(d).to_vec();
        blk.extend_from_slice(&qh.to_le_bytes());
        blk.extend_from_slice(&qs);
        let got = decode(Dtype::Q5_0, &blk);
        for (i, &c) in codes.iter().enumerate() {
            assert_eq!(got[i], (c as i32 - 16) as f32 * d, "element {i}");
        }

        // Q8_0: signed bytes.
        let mut blk = half(0.25).to_vec();
        let codes: Vec<i8> = (0..32).map(|i| (i * 9 - 128) as i8).collect();
        blk.extend(codes.iter().map(|&c| c as u8));
        let got = decode(Dtype::Q8_0, &blk);
        for (i, &c) in codes.iter().enumerate() {
            assert_eq!(got[i], f32::from(c) * 0.25);
        }
    }

    #[test]
    fn q4_k_block() {
        // Eight sub-blocks of 32 elements, each with a 6-bit scale and a 6-bit minimum.
        let (d, dmin) = (0.125f32, 0.0625f32);
        let scales: [u8; 8] = [1, 17, 33, 63, 2, 40, 21, 62];
        let mins: [u8; 8] = [0, 5, 63, 31, 48, 9, 60, 1];
        let code = |s: usize, l: usize| ((s * 5 + l * 3) % 16) as u8;
        let mut sc = [0u8; 12];
        for j in 0..4 {
            // Low 6 bits: scale / min of sub-blocks 0..4; top 2 bits: the high bits of 4..8.
            sc[j] = scales[j] | ((scales[j + 4] >> 4) << 6);
            sc[j + 4] = mins[j] | ((mins[j + 4] >> 4) << 6);
            sc[j + 8] = (scales[j + 4] & 0xF) | ((mins[j + 4] & 0xF) << 4);
        }
        let mut qs = [0u8; 128];
        for s in 0..8 {
            for l in 0..32 {
                qs[(s / 2) * 32 + l] |= code(s, l) << (4 * (s % 2));
            }
        }
        let mut blk = Vec::new();
        blk.extend_from_slice(&half(d));
        blk.extend_from_slice(&half(dmin));
        blk.extend_from_slice(&sc);
        blk.extend_from_slice(&qs);
        assert_eq!(blk.len(), 144);
        let got = decode(Dtype::Q4_K, &blk);
        for s in 0..8 {
            for l in 0..32 {
                let want =
                    d * f32::from(scales[s]) * f32::from(code(s, l)) - dmin * f32::from(mins[s]);
                assert_eq!(got[s * 32 + l], want, "sub-block {s}, element {l}");
            }
        }
    }

    #[test]
    fn q5_k_block() {
        // Q4_K's eight sub-blocks of 32 with 6-bit scales and minimums, and 5-bit codes: the
        // fifth bit of element l of sub-block s is bit s of qh[l].
        let (d, dmin) = (0.25f32, 0.03125f32);
        let scales: [u8; 8] = [3, 63, 18, 1, 44, 27, 9, 50];
        let mins: [u8; 8] = [7, 0, 61, 33, 12, 63, 2, 40];
        let code = |s: usize, l: usize| ((s * 9 + l * 7 + 1) % 32) as u8;
        let mut sc = [0u8; 12];
        for j in 0..4 {
            sc[j] = scales[j] | ((scales[j + 4] >> 4) << 6);
            sc[j + 4] = mins[j] | ((mins[j + 4] >> 4) << 6);
            sc[j + 8] = (scales[j + 4] & 0xF) | ((mins[j + 4] & 0xF) << 4);
        }
        let mut qh = [0u8; 32];
        let mut qs = [0u8; 128];
        for s in 0..8 {
            for l in 0..32 {
                let c = code(s, l);
                qs[(s / 2) * 32 + l] |= (c & 0xF) << (4 * (s % 2));
                qh[l] |= (c >> 4) << s;
            }
        }
        let mut blk = Vec::new();
        blk.extend_from_slice(&half(d));
        blk.extend_from_slice(&half(dmin));
        blk.extend_from_slice(&sc);
        blk.extend_from_slice(&qh);
        blk.extend_from_slice(&qs);
        assert_eq!(blk.len(), 176);
        let got = decode(Dtype::Q5_K, &blk);
        for s in 0..8 {
            for l in 0..32 {
                let want =
                    d * f32::from(scales[s]) * f32::from(code(s, l)) - dmin * f32::from(mins[s]);
                assert_eq!(got[s * 32 + l], want, "sub-block {s}, element {l}");
            }
        }
    }

    #[test]
    fn iq4_nl_block() {
        // Every code 0..16 appears in both halves, and no byte holds the same code in both of
        // its nibbles (so the order of the halves is tested); the table is llama.cpp's
        // `kvalues_iq4nl`.
        let table = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        let d = 0.0625f32;
        let code = |i: usize| ((i * 5 + 3 + 7 * (i / 16)) % 16) as u8;
        assert!((0..16).all(|j| code(j) != code(j + 16)));
        let mut blk = half(d).to_vec();
        for j in 0..16 {
            blk.push(code(j) | (code(j + 16) << 4));
        }
        let got = decode(Dtype::IQ4_NL, &blk);
        for i in 0..32 {
            assert_eq!(
                got[i],
                d * table[usize::from(code(i))] as f32,
                "element {i}"
            );
        }
        // Two blocks in a row are decoded independently.
        let mut two = blk.clone();
        two.extend_from_slice(&half(-2.0));
        two.extend_from_slice(&blk[2..]);
        let got = decode(Dtype::IQ4_NL, &two);
        for i in 0..32 {
            assert_eq!(got[32 + i], -2.0 * table[usize::from(code(i))] as f32);
        }
    }

    #[test]
    fn q6_k_block() {
        // 16 sub-blocks of 16 elements with a signed 8-bit scale each; 6-bit codes, offset 32.
        let d = 0.03125f32;
        let scales: Vec<i8> = (0..16).map(|i| (i * 13 - 100) as i8).collect();
        let code = |i: usize| ((i * 11 + 5) % 64) as u8;
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for i in 0..256 {
            // Element i sits in half h = i / 128, quarter k = (i % 128) / 32, lane l = i % 32.
            let (h, k, l) = (i / 128, (i % 128) / 32, i % 32);
            let c = code(i);
            // Low 4 bits: quarters 0 and 2 share byte l, quarters 1 and 3 share byte l + 32.
            ql[h * 64 + l + 32 * (k % 2)] |= (c & 0xF) << (4 * (k / 2));
            // High 2 bits: four quarters packed into byte l.
            qh[h * 32 + l] |= (c >> 4) << (2 * k);
        }
        let mut blk = Vec::new();
        blk.extend_from_slice(&ql);
        blk.extend_from_slice(&qh);
        blk.extend(scales.iter().map(|&s| s as u8));
        blk.extend_from_slice(&half(d));
        assert_eq!(blk.len(), 210);
        let got = decode(Dtype::Q6_K, &blk);
        for i in 0..256 {
            let want = d * f32::from(scales[i / 16]) * (i32::from(code(i)) - 32) as f32;
            assert_eq!(got[i], want, "element {i}");
        }
    }

    #[test]
    fn wrong_sizes_and_other_formats_are_refused() {
        let mut out = [0.0f32; 32];
        assert!(dequantize_row(Dtype::Q8_0, &[0; 33], &mut out).is_err());
        assert!(dequantize_row(Dtype::Q4_K, &[0; 144], &mut out).is_err());
        assert!(dequantize_row(Dtype::Q5_K, &[0; 175], &mut [0.0f32; 256]).is_err());
        let mut out = [0.0f32; 256];
        let err = dequantize_row(Dtype::IQ4_XS, &[0; 136], &mut out).unwrap_err();
        assert!(err.to_string().contains("iq4_xs"), "{err}");
        // Decoded, so a model may use them (the CPU runs them), but not yet run by the GPU
        // kernels.
        for dtype in [Dtype::Q5_K, Dtype::IQ4_NL] {
            assert!(!weight_dtype_supported(dtype) && weight_dtype_decoded(dtype));
        }
        assert!(weight_dtype_supported(Dtype::Q6_K) && weight_dtype_decoded(Dtype::Q6_K));
        assert!(!weight_dtype_decoded(Dtype::IQ4_XS));
        // Every format listed as decoded is decoded.
        for dtype in DECODED_WEIGHT_DTYPES {
            let layout = dtype.layout();
            let mut out = vec![0.0f32; layout.block_elems as usize];
            dequantize_row(dtype, &vec![0; layout.block_bytes as usize], &mut out).unwrap();
        }
        assert!(
            SUPPORTED_WEIGHT_DTYPES
                .iter()
                .all(|d| DECODED_WEIGHT_DTYPES.contains(d))
        );
    }
}
