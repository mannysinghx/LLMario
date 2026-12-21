//! The CPU backend's arithmetic kernels.
//!
//! Every kernel exists in a plain scalar form, which is the reference, and the three that
//! dominate the run time (dot product, `y += a * x`, sum of squares) also in NEON. The backend
//! picks one set when it is built ([`Ops`]) and uses it for everything, so "scalar" and "NEON"
//! are two complete, comparable backends.

/// Which instruction set the CPU backend's kernels use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdLevel {
    /// Plain Rust, one element at a time, in index order.
    Scalar,
    /// ARM NEON with fused multiply-add (AArch64).
    Neon,
}

impl SimdLevel {
    /// The fastest level this build can run.
    pub fn best() -> SimdLevel {
        if cfg!(all(target_arch = "aarch64", target_feature = "neon")) {
            SimdLevel::Neon
        } else {
            SimdLevel::Scalar
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Neon => "neon",
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Ops {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub packed_dot: bool,
    pub dot: fn(&[f32], &[f32]) -> f32,
    /// `y[i] += a * x[i]`.
    pub axpy: fn(f32, &[f32], &mut [f32]),
    pub sum_squares: fn(&[f32]) -> f32,
}

impl Ops {
    /// The kernels of `level`, or `None` if this build cannot run them.
    pub fn for_level(level: SimdLevel) -> Option<Ops> {
        match level {
            SimdLevel::Scalar => Some(Ops {
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                packed_dot: false,
                dot: scalar::dot,
                axpy: scalar::axpy,
                sum_squares: scalar::sum_squares,
            }),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            SimdLevel::Neon => Some(Ops {
                packed_dot: std::arch::is_aarch64_feature_detected!("dotprod"),
                dot: neon::dot,
                axpy: neon::axpy,
                sum_squares: neon::sum_squares,
            }),
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            SimdLevel::Neon => None,
        }
    }
}

pub(crate) mod scalar {
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut sum = 0.0f32;
        for (x, y) in a.iter().zip(b) {
            sum += x * y;
        }
        sum
    }

    pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        for (yi, xi) in y.iter_mut().zip(x) {
            *yi += a * xi;
        }
    }

    pub fn sum_squares(x: &[f32]) -> f32 {
        let mut sum = 0.0f32;
        for v in x {
            sum += v * v;
        }
        sum
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon {
    use std::arch::aarch64::*;

    // Recent compilers treat value-only NEON intrinsics as safe where NEON is statically
    // enabled, older ones (down to the declared minimum) as unsafe; the blocks below serve
    // both, hence the allowance.
    #[allow(unused_unsafe)]
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let n = a.len();
        let blocks = n / 16;
        // SAFETY: NEON is statically enabled for this module (see its `cfg`). Every load reads
        // four floats starting at an index below `blocks * 16 <= n`, inside both slices.
        let mut sum = unsafe {
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut s2 = vdupq_n_f32(0.0);
            let mut s3 = vdupq_n_f32(0.0);
            for i in 0..blocks {
                let o = i * 16;
                s0 = vfmaq_f32(s0, vld1q_f32(pa.add(o)), vld1q_f32(pb.add(o)));
                s1 = vfmaq_f32(s1, vld1q_f32(pa.add(o + 4)), vld1q_f32(pb.add(o + 4)));
                s2 = vfmaq_f32(s2, vld1q_f32(pa.add(o + 8)), vld1q_f32(pb.add(o + 8)));
                s3 = vfmaq_f32(s3, vld1q_f32(pa.add(o + 12)), vld1q_f32(pb.add(o + 12)));
            }
            vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)))
        };
        for i in blocks * 16..n {
            sum += a[i] * b[i];
        }
        sum
    }

    #[allow(unused_unsafe)]
    pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        let n = x.len();
        let blocks = n / 4;
        // SAFETY: NEON is statically enabled. Every load and store covers four floats starting
        // at an index below `blocks * 4 <= n`, inside both slices, and `x` and `y` are distinct
        // borrows.
        unsafe {
            let (px, py) = (x.as_ptr(), y.as_mut_ptr());
            let va = vdupq_n_f32(a);
            for i in 0..blocks {
                let o = i * 4;
                vst1q_f32(
                    py.add(o),
                    vfmaq_f32(vld1q_f32(py.add(o)), va, vld1q_f32(px.add(o))),
                );
            }
        }
        for i in blocks * 4..n {
            y[i] += a * x[i];
        }
    }

    #[allow(unused_unsafe)]
    pub fn sum_squares(x: &[f32]) -> f32 {
        let n = x.len();
        let blocks = n / 8;
        // SAFETY: NEON is statically enabled. Every load reads four floats starting at an index
        // below `blocks * 8 <= n`.
        let mut sum = unsafe {
            let p = x.as_ptr();
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            for i in 0..blocks {
                let o = i * 8;
                let (a, b) = (vld1q_f32(p.add(o)), vld1q_f32(p.add(o + 4)));
                s0 = vfmaq_f32(s0, a, a);
                s1 = vfmaq_f32(s1, b, b);
            }
            vaddvq_f32(vaddq_f32(s0, s1))
        };
        for v in &x[blocks * 8..] {
            sum += v * v;
        }
        sum
    }
}

/// `y = x / sqrt(mean(x^2) + eps) * weight`.
pub(crate) fn rms_norm(ops: &Ops, x: &[f32], weight: &[f32], eps: f32, y: &mut [f32]) {
    let scale = 1.0 / ((ops.sum_squares)(x) / x.len() as f32 + eps).sqrt();
    for ((yi, xi), wi) in y.iter_mut().zip(x).zip(weight) {
        *yi = xi * scale * wi;
    }
}

/// Rotates the pairs of one head in place. `cs` is the head's row of the rotary table:
/// `(cos, sin)` per pair.
pub(crate) fn rope(head: &mut [f32], cs: &[f32], half_split: bool) {
    let half = head.len() / 2;
    for i in 0..half {
        let (ia, ib) = if half_split {
            (i, i + half)
        } else {
            (2 * i, 2 * i + 1)
        };
        let (a, b) = (head[ia], head[ib]);
        let (c, s) = (cs[2 * i], cs[2 * i + 1]);
        head[ia] = a * c - b * s;
        head[ib] = a * s + b * c;
    }
}

/// Replaces `scores` by their softmax.
pub(crate) fn softmax(scores: &mut [f32]) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
        sum += *s;
    }
    let inv = 1.0 / sum;
    for s in scores.iter_mut() {
        *s *= inv;
    }
}

/// `1 / (1 + e^-x)`, as ggml computes it.
#[inline]
#[cfg_attr(not(test), allow(dead_code))] // Qwen4's blocks, wired in stage 4
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `x * sigmoid(x)`, as ggml computes it.
#[inline]
#[cfg_attr(not(test), allow(dead_code))] // Qwen4's blocks, wired in stage 4
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `ln(1 + e^x)`, and `x` itself above 20, as ggml computes it.
#[inline]
#[cfg_attr(not(test), allow(dead_code))] // Qwen4's blocks, wired in stage 4
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// `x = x / sqrt(mean(x^2) + eps) * weight`, in place.
#[cfg_attr(not(test), allow(dead_code))] // Qwen4's blocks, wired in stage 4
pub(crate) fn rms_norm_in_place(ops: &Ops, x: &mut [f32], weight: &[f32], eps: f32) {
    let scale = 1.0 / ((ops.sum_squares)(x) / x.len() as f32 + eps).sqrt();
    for (xi, wi) in x.iter_mut().zip(weight) {
        *xi = *xi * scale * wi;
    }
}

/// `gate[i] = silu(gate[i]) * up[i]`, the SwiGLU activation.
pub(crate) fn swiglu(gate: &mut [f32], up: &[f32]) {
    for (g, u) in gate.iter_mut().zip(up) {
        *g = *g / (1.0 + (-*g).exp()) * u;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(2_654_435_761) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn scalar_kernels_match_f64_arithmetic() {
        let (a, b) = (data(103, 1), data(103, 2));
        let want: f64 = a
            .iter()
            .zip(&b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        assert!((f64::from(scalar::dot(&a, &b)) - want).abs() < 1e-5);
        let want: f64 = a.iter().map(|x| f64::from(*x) * f64::from(*x)).sum();
        assert!((f64::from(scalar::sum_squares(&a)) - want).abs() < 1e-5);
        let mut y = b.clone();
        scalar::axpy(0.5, &a, &mut y);
        for i in 0..103 {
            assert_eq!(y[i], b[i] + 0.5 * a[i]);
        }
    }

    /// Every length from 0 to 67 covers each kernel's vector loop, its tail and the empty case.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[test]
    fn neon_kernels_match_the_scalar_ones() {
        for n in 0..68 {
            let (a, b) = (data(n, 3 + n as u32), data(n, 100 + n as u32));
            let tol = 1e-5 * (n as f32).max(1.0);
            assert!(
                (neon::dot(&a, &b) - scalar::dot(&a, &b)).abs() <= tol,
                "dot, n = {n}"
            );
            assert!(
                (neon::sum_squares(&a) - scalar::sum_squares(&a)).abs() <= tol,
                "sum_squares, n = {n}"
            );
            let (mut y1, mut y2) = (b.clone(), b.clone());
            neon::axpy(-0.75, &a, &mut y1);
            scalar::axpy(-0.75, &a, &mut y2);
            for i in 0..n {
                assert!((y1[i] - y2[i]).abs() <= 1e-6, "axpy, n = {n}, element {i}");
            }
        }
        assert_eq!(SimdLevel::best(), SimdLevel::Neon);
    }

    #[test]
    fn rms_norm_softmax_swiglu_and_rope() {
        let ops = Ops::for_level(SimdLevel::Scalar).unwrap();
        let x = [3.0f32, -4.0, 0.0, 0.0];
        let mut y = [0.0f32; 4];
        // mean(x^2) = 25 / 4; eps = 0: scale = 1 / 2.5.
        rms_norm(&ops, &x, &[1.0, 2.0, 3.0, 4.0], 0.0, &mut y);
        assert!((y[0] - 1.2).abs() < 1e-6 && (y[1] + 3.2).abs() < 1e-6 && y[2] == 0.0);

        let mut s = [0.0f32, 2f32.ln(), 1000.0 - 1000.0];
        softmax(&mut s);
        assert!((s[0] - 0.25).abs() < 1e-6 && (s[1] - 0.5).abs() < 1e-6);
        let mut big = [1000.0f32, 1000.0];
        softmax(&mut big);
        assert_eq!(big, [0.5, 0.5]);

        let mut g = [0.0f32, 1.0, -30.0];
        swiglu(&mut g, &[5.0, 2.0, 1.0]);
        assert_eq!(g[0], 0.0);
        assert!((g[1] - 2.0 / (1.0 + (-1f32).exp())).abs() < 1e-6);
        assert!(g[2].abs() < 1e-10);

        // A quarter turn on the first pair, none on the second.
        let cs = [0.0f32, 1.0, 1.0, 0.0];
        let mut adjacent = [1.0f32, 2.0, 3.0, 4.0];
        rope(&mut adjacent, &cs, false);
        assert_eq!(adjacent, [-2.0, 1.0, 3.0, 4.0]);
        let mut split = [1.0f32, 2.0, 3.0, 4.0];
        rope(&mut split, &cs, true);
        assert_eq!(split, [-3.0, 2.0, 1.0, 4.0]);
    }
}
