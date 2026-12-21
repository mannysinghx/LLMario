//! Direct Kimi CPU products. Pack each input once per projection and
//! consume the GGUF rows in place. Scalar execution keeps the f32 reference.
use super::{Matrix, PART_ROWS, PARTS_PER_THREAD, Parted, Workers};
use crate::{dequant::get_scale_min_k4, f16::f16_to_f32};
use engine_weights::Dtype;
use std::arch::aarch64::*;

#[derive(Clone)]
pub(super) struct Block {
    q: [i8; 256],
    scale: f32,
    sum: [i32; 8],
}

impl Block {
    fn pack(src: &[f32]) -> Self {
        let max = src.iter().fold(0f32, |a, b| a.max(b.abs()));
        let mut b = Self {
            q: [0; 256],
            scale: max / 127.,
            sum: [0; 8],
        };
        if max > 0. {
            let inv = 127. / max;
            for (i, x) in src.iter().enumerate() {
                let q = (x * inv).round_ties_even() as i8;
                b.q[i] = q;
                b.sum[i / 32] += i32::from(q);
            }
        }
        b
    }
}

#[inline(always)]
fn half(w: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([w[i], w[i + 1]]))
}

// SAFETY contract: callers dispatch only on CPUs with FEAT_DotProd.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot(a: int8x16_t, b: int8x16_t) -> i32 {
    let mut r = vdupq_n_s32(0);
    // SAFETY: guarded by the feature check in product. SDOT only reads the
    // two vector operands and accumulates into r. No loads or stores.
    unsafe {
        std::arch::asm!("sdot {r:v}.4s, {a:v}.16b, {b:v}.16b",
        r=inout(vreg) r,a=in(vreg) a,b=in(vreg) b,options(pure,nomem,nostack,preserves_flags));
    }
    vaddvq_s32(r)
}

#[target_feature(enable = "dotprod")]
unsafe fn row(kind: Dtype, bytes: &[u8], x: &[Block]) -> f32 {
    let mut total = 0.;
    let stride = match kind {
        Dtype::Q4_K => 144,
        Dtype::Q5_K => 176,
        Dtype::Q6_K => 210,
        Dtype::Q8_0 => 272,
        _ => unreachable!(),
    };
    for (w, b) in bytes.chunks_exact(stride).zip(x) {
        let mask = vdupq_n_u8(15);
        // SAFETY: the chunks above hold one complete 256-value group. All
        // loads below cover exactly 16 lanes within the indicated sub-block.
        unsafe {
            let input = |j: usize| vld1q_s8(b.q.as_ptr().add(j * 16));
            let load = |i: usize| vld1q_u8(w.as_ptr().add(i));
            if kind == Dtype::Q6_K {
                let mut sum = 0;
                for j in 0..16 {
                    let lo = load((j / 8) * 64 + (j % 4) * 16);
                    let lo = if j & 4 == 0 {
                        vandq_u8(lo, mask)
                    } else {
                        vshrq_n_u8::<4>(lo)
                    };
                    let hi = load(128 + (j / 8) * 32 + (j % 2) * 16);
                    let bits = vandq_u8(
                        vshlq_u8(hi, vdupq_n_s8(4 - 2 * ((j / 2) % 4) as i8)),
                        vdupq_n_u8(48),
                    );
                    let q = vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(lo, bits), vdupq_n_u8(32)));
                    sum += i32::from(w[192 + j] as i8) * dot(q, input(j));
                }
                total += b.scale * half(w, 208) * sum as f32;
            } else if kind == Dtype::Q8_0 {
                for j in 0..8 {
                    let i = 34 * j;
                    let sum = dot(vreinterpretq_s8_u8(load(i + 2)), input(2 * j))
                        + dot(vreinterpretq_s8_u8(load(i + 18)), input(2 * j + 1));
                    total += b.scale * half(w, i) * sum as f32;
                }
            } else {
                let five = kind == Dtype::Q5_K;
                let mut sum = 0;
                let mut correction = 0;
                for (j, &input_sum) in b.sum.iter().enumerate() {
                    let (scale, min) = get_scale_min_k4(j, &w[4..16]);
                    let mut part = 0;
                    for k in 0..2 {
                        let v = load(if five { 48 } else { 16 } + (j / 2) * 32 + k * 16);
                        let mut q = if j % 2 == 0 {
                            vandq_u8(v, mask)
                        } else {
                            vshrq_n_u8::<4>(v)
                        };
                        if five {
                            let hi = vshlq_u8(load(16 + 16 * k), vdupq_n_s8(4 - j as i8));
                            q = vorrq_u8(q, vandq_u8(hi, vdupq_n_u8(16)));
                        }
                        part += dot(vreinterpretq_s8_u8(q), input(2 * j + k));
                    }
                    sum += i32::from(scale) * part;
                    correction += i32::from(min) * input_sum;
                }
                total += b.scale * (half(w, 0) * sum as f32 - half(w, 2) * correction as f32);
            }
        }
    }
    total
}

pub(super) fn product(
    workers: &mut Workers,
    m: &Matrix,
    weights: &[u8],
    xs: &[f32],
    ys: &mut [f32],
) -> bool {
    if !matches!(
        m.dtype,
        Dtype::Q4_K | Dtype::Q5_K | Dtype::Q6_K | Dtype::Q8_0
    ) || m.cols % 256 != 0
        || !std::arch::is_aarch64_feature_detected!("dotprod")
    {
        return false;
    }
    let mut packed = std::mem::take(&mut workers.packed);
    packed.clear();
    packed.extend(xs.chunks_exact(256).map(Block::pack));
    let per = (m.rows.div_ceil(workers.threads() * PARTS_PER_THREAD)).max(PART_ROWS);
    let dst = Parted::new(ys);
    workers.run(m.rows.div_ceil(per), &|_, p| {
        for i in p * per..m.rows.min((p + 1) * per) {
            let w = &weights[i * m.row_bytes..(i + 1) * m.row_bytes];
            for (t, x) in packed.chunks_exact(m.cols / 256).enumerate() {
                // SAFETY: each work item owns distinct output rows. The input
                // and output shapes are checked by matmul and dotprod above.
                unsafe {
                    dst.set(t * m.rows + i, row(m.dtype, w, x));
                }
            }
        }
    });
    workers.packed = packed;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_dot_matches_decoded_weights() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        for (kind, size) in [
            (Dtype::Q4_K, 144),
            (Dtype::Q5_K, 176),
            (Dtype::Q6_K, 210),
            (Dtype::Q8_0, 272),
        ] {
            let mut w: Vec<u8> = (0..size)
                .map(|i| ((i * 127 + 23) ^ (i * 41)) as u8)
                .collect();
            for i in match kind {
                Dtype::Q6_K => vec![208],
                Dtype::Q8_0 => (0..8).map(|i| 34 * i).collect(),
                _ => vec![0, 2],
            } {
                w[i..i + 2].copy_from_slice(&[0, 0x30]);
            }
            let mut decoded = [0.; 256];
            crate::dequant::dequantize_row(kind, &w, &mut decoded).unwrap();
            let input: Vec<_> = (0..256).map(|i| ((i * 19) % 255 - 127) as f32).collect();
            let packed = Block::pack(&input);
            let reference: f32 = decoded.iter().zip(input).map(|(a, b)| a * b).sum();
            // SAFETY: feature checked above and w contains a full group.
            let got = unsafe { row(kind, &w, &[packed]) };
            assert_eq!(got, reference, "{kind}");
        }
    }
}
