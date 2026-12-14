//! Hyper-connections: Qwen4 keeps `streams` copies of the residual stream in place of one, and
//! each block reads a mix of them and writes back to each with its own weight (llama.cpp b13132,
//! `build_hc_mix` and `build_hc_combine` in `qwen4exp.cpp`).
//!
//! The caller does the matrix products. For one block of one token, with `x` the token's
//! `streams` residual rows (stream after stream, `hidden` each):
//!
//! 1. [`hc_norm`]: `xn` = each stream RMS-normalised, times the `[hidden, streams]` norm weights
//!    (the converter folded them to `1 + w`).
//! 2. `down = W_down xn` (rank rows), or with the combined matrix `[W_down; W_inject] xn`
//!    (rank + `streams` rows); then [`hc_down_finish`]: everything divided by `streams`, and
//!    `silu` on the first `rank` values. A separate `W_inject xn` is finished the same way with
//!    no `silu` (`rank` 0).
//! 3. `gate = W_up lo` (`streams * hidden` rows); then [`hc_mixed`]: the block's input is the
//!    mean over the streams of `xn * sigmoid(gate)`.
//! 4. After the block, [`hc_combine`]: stream `s` gains `out * 2 * sigmoid(inject[s])`.
//!
//! The model's head is a mix with no inject (steps 1 to 3); it is the final norm, and no other
//! norm follows it. The streams start as copies of the token's embedding ([`hc_expand`]).

use super::ops::{Ops, rms_norm_in_place, sigmoid, silu};

/// Step 1: `xn` = every stream RMS-normalised, times its own `hidden` norm weights.
pub(crate) fn hc_norm(ops: &Ops, hidden: usize, eps: f32, x: &[f32], w: &[f32], xn: &mut [f32]) {
    debug_assert_eq!(x.len(), xn.len());
    debug_assert_eq!(w.len(), x.len());
    xn.copy_from_slice(x);
    for (row, ws) in xn.chunks_exact_mut(hidden).zip(w.chunks_exact(hidden)) {
        rms_norm_in_place(ops, row, ws, eps);
    }
}

/// Step 2: divides every value by `streams` and applies `silu` to the first `rank` of them.
pub(crate) fn hc_down_finish(down: &mut [f32], rank: usize, streams: usize) {
    let scale = 1.0 / streams as f32;
    for (i, d) in down.iter_mut().enumerate() {
        *d *= scale;
        if i < rank {
            *d = silu(*d);
        }
    }
}

/// Step 3: `mixed` = the mean over the streams of `xn * sigmoid(gate)`, adding the streams in
/// order and dividing at the end, as ggml does.
pub(crate) fn hc_mixed(hidden: usize, xn: &[f32], gate: &[f32], mixed: &mut [f32]) {
    debug_assert_eq!(xn.len(), gate.len());
    debug_assert_eq!(mixed.len(), hidden);
    let streams = xn.len() / hidden;
    mixed.fill(0.0);
    for (xs, gs) in xn.chunks_exact(hidden).zip(gate.chunks_exact(hidden)) {
        for ((m, x), g) in mixed.iter_mut().zip(xs).zip(gs) {
            *m += x * sigmoid(*g);
        }
    }
    let scale = 1.0 / streams as f32;
    for m in mixed {
        *m *= scale;
    }
}

/// Step 4: stream `s` of `residual` gains `out * 2 * sigmoid(inject[s])`; an inject of 0 is a
/// plain residual add.
pub(crate) fn hc_combine(residual: &mut [f32], out: &[f32], inject: &[f32]) {
    let hidden = out.len();
    debug_assert_eq!(residual.len(), hidden * inject.len());
    for (row, inj) in residual.chunks_exact_mut(hidden).zip(inject) {
        let w = 2.0 * sigmoid(*inj);
        for (r, o) in row.iter_mut().zip(out) {
            *r += o * w;
        }
    }
}

/// The streams before the first layer: copies of the token's embedding.
pub(crate) fn hc_expand(embedding: &[f32], residual: &mut [f32]) {
    for row in residual.chunks_exact_mut(embedding.len()) {
        row.copy_from_slice(embedding);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc_count::allocations;
    use crate::cpu::ops::SimdLevel;

    fn data(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
            })
            .collect()
    }

    fn matvec(m: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
        m.chunks_exact(cols)
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    const HC: usize = 4;
    const HIDDEN: usize = 16;
    const RANK: usize = 5;
    const EPS: f32 = 1e-6;

    struct Weights {
        norm: Vec<f32>,
        down: Vec<f32>,
        inject: Vec<f32>,
        up: Vec<f32>,
    }

    fn weights() -> Weights {
        Weights {
            norm: data(HC * HIDDEN, 1).iter().map(|x| 1.0 + 0.2 * x).collect(),
            down: data(RANK * HC * HIDDEN, 2),
            inject: data(HC * HC * HIDDEN, 3),
            up: data(HC * HIDDEN * RANK, 4),
        }
    }

    /// llama.cpp's mix in `f64`: the grouped norm, `silu(W_down xn / hc)`, `W_up lo`, the
    /// mean of `xn * sigmoid(gate)`, and `W_inject xn / hc`.
    fn reference(w: &Weights, x: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let f = |v: &f32| f64::from(*v);
        let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
        let mut xn = vec![0.0f64; HC * HIDDEN];
        for s in 0..HC {
            let row = &x[s * HIDDEN..(s + 1) * HIDDEN];
            let rms = (row.iter().map(|a| f(a) * f(a)).sum::<f64>() / HIDDEN as f64
                + f64::from(EPS))
            .sqrt();
            for i in 0..HIDDEN {
                xn[s * HIDDEN + i] = f(&row[i]) / rms * f(&w.norm[s * HIDDEN + i]);
            }
        }
        let mv = |m: &[f32], v: &[f64]| -> Vec<f64> {
            m.chunks_exact(v.len())
                .map(|r| r.iter().zip(v).map(|(a, b)| f(a) * b).sum())
                .collect()
        };
        let lo: Vec<f64> = mv(&w.down, &xn)
            .iter()
            .map(|d| {
                let d = d / HC as f64;
                d * sig(d)
            })
            .collect();
        let gate = mv(&w.up, &lo);
        let mut mixed = vec![0.0f64; HIDDEN];
        for s in 0..HC {
            for i in 0..HIDDEN {
                mixed[i] += xn[s * HIDDEN + i] * sig(gate[s * HIDDEN + i]) / HC as f64;
            }
        }
        let inject = mv(&w.inject, &xn).iter().map(|v| v / HC as f64).collect();
        (mixed, inject)
    }

    /// The mix as the caller will run it: with the combined matrix when `combined`.
    fn mix(ops: &Ops, w: &Weights, x: &[f32], combined: bool) -> (Vec<f32>, Vec<f32>) {
        let mut xn = vec![0.0; HC * HIDDEN];
        hc_norm(ops, HIDDEN, EPS, x, &w.norm, &mut xn);
        let (lo, inject) = if combined {
            let both: Vec<f32> = w.down.iter().chain(&w.inject).copied().collect();
            let mut d = matvec(&both, HC * HIDDEN, &xn);
            hc_down_finish(&mut d, RANK, HC);
            let inject = d.split_off(RANK);
            (d, inject)
        } else {
            let mut lo = matvec(&w.down, HC * HIDDEN, &xn);
            hc_down_finish(&mut lo, RANK, HC);
            let mut inject = matvec(&w.inject, HC * HIDDEN, &xn);
            hc_down_finish(&mut inject, 0, HC);
            (lo, inject)
        };
        let gate = matvec(&w.up, RANK, &lo);
        let mut mixed = vec![0.0; HIDDEN];
        hc_mixed(HIDDEN, &xn, &gate, &mut mixed);
        (mixed, inject)
    }

    #[test]
    fn the_mix_matches_the_reference_with_either_inject_matrix() {
        let w = weights();
        let x: Vec<f32> = data(HC * HIDDEN, 5).iter().map(|v| 3.0 * v).collect();
        let (want_mixed, want_inject) = reference(&w, &x);
        for level in [SimdLevel::Scalar, SimdLevel::best()] {
            let ops = Ops::for_level(level).unwrap();
            for combined in [false, true] {
                let (mixed, inject) = mix(&ops, &w, &x, combined);
                for (g, r) in mixed.iter().zip(&want_mixed) {
                    assert!((f64::from(*g) - r).abs() < 1e-5, "{combined}: {g} vs {r}");
                }
                assert_eq!(inject.len(), HC);
                for (g, r) in inject.iter().zip(&want_inject) {
                    assert!((f64::from(*g) - r).abs() < 1e-5, "{combined}: {g} vs {r}");
                }
            }
        }
    }

    #[test]
    fn each_stream_gets_its_own_weight_back() {
        let out = data(HIDDEN, 6);
        let inject = [0.0f32, 1.5, -2.0, 0.25];
        let before = data(HC * HIDDEN, 7);
        let mut res = before.clone();
        hc_combine(&mut res, &out, &inject);
        for s in 0..HC {
            let w = 2.0 / (1.0 + (-f64::from(inject[s])).exp());
            for i in 0..HIDDEN {
                let want = f64::from(before[s * HIDDEN + i]) + f64::from(out[i]) * w;
                assert!((f64::from(res[s * HIDDEN + i]) - want).abs() < 1e-6);
            }
        }
        // An inject of zero is a plain residual add.
        for i in 0..HIDDEN {
            assert_eq!(res[i], before[i] + out[i]);
        }
    }

    #[test]
    fn the_streams_start_as_copies_of_the_embedding() {
        let e = data(HIDDEN, 8);
        let mut res = vec![0.0; HC * HIDDEN];
        hc_expand(&e, &mut res);
        for row in res.chunks_exact(HIDDEN) {
            assert_eq!(row, &e[..]);
        }
    }

    #[test]
    fn a_mix_and_combine_allocate_nothing() {
        let w = weights();
        let ops = Ops::for_level(SimdLevel::best()).unwrap();
        let x = data(HC * HIDDEN, 9);
        let (mut xn, mut down) = (vec![0.0; HC * HIDDEN], data(RANK + HC, 10));
        let (gate, mut mixed, mut res) = (data(HC * HIDDEN, 11), vec![0.0; HIDDEN], x.clone());
        let n = allocations(|| {
            hc_expand(&x[..HIDDEN], &mut res);
            hc_norm(&ops, HIDDEN, EPS, &x, &w.norm, &mut xn);
            hc_down_finish(&mut down, RANK, HC);
            hc_mixed(HIDDEN, &xn, &gate, &mut mixed);
            hc_combine(&mut res, &mixed, &down[RANK..]);
        });
        assert_eq!(n, 0);
    }
}
