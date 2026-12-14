//! Qwen4's attention around the attention itself: a query that carries an output gate, a
//! rotation of only part of each head, and the gate applied to the attention output
//! (llama.cpp b13132, `qwen4exp.cpp`, `build_layer_attn`).
//!
//! Each function works on one token's rows. They are wired into the forward pass with Qwen4's
//! recipe (stage 4 of `docs/MODEL_SUPPORT_PLAN.md`).

use super::ops::{self, sigmoid};

/// Splits one token's packed query `[q_0 | gate_0 | q_1 | gate_1 | ...]` (each part
/// `head_dim` wide) into the queries and the gates, head after head.
pub(crate) fn split_query_gate(packed: &[f32], head_dim: usize, q: &mut [f32], gate: &mut [f32]) {
    debug_assert_eq!(packed.len(), 2 * q.len());
    debug_assert_eq!(q.len(), gate.len());
    for ((pair, qh), gh) in packed
        .chunks_exact(2 * head_dim)
        .zip(q.chunks_exact_mut(head_dim))
        .zip(gate.chunks_exact_mut(head_dim))
    {
        qh.copy_from_slice(&pair[..head_dim]);
        gh.copy_from_slice(&pair[head_dim..]);
    }
}

/// `attn *= sigmoid(gate)`, element by element.
pub(crate) fn apply_output_gate(attn: &mut [f32], gate: &[f32]) {
    debug_assert_eq!(attn.len(), gate.len());
    for (a, g) in attn.iter_mut().zip(gate) {
        *a *= sigmoid(*g);
    }
}

/// Rotates the first `cs.len()` dimensions of one head by the half-split pairing (ggml's NEOX,
/// MROPE and IMROPE modes) and leaves the rest of the head as it is. `cs` is the token's row of
/// the rotation table ([`crate::rope::imrope_text_table`]).
pub(crate) fn rotate_partial(head: &mut [f32], cs: &[f32]) {
    debug_assert!(cs.len() <= head.len());
    ops::rope(&mut head[..cs.len()], cs, true);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc_count::allocations;
    use crate::rope::imrope_text_table;

    fn data(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 11) as f64 / (1u64 << 53) as f64 * 4.0 - 2.0) as f32
            })
            .collect()
    }

    #[test]
    fn the_packed_query_splits_head_by_head() {
        let (heads, hd) = (3, 4);
        let packed: Vec<f32> = (0..heads * 2 * hd).map(|i| i as f32).collect();
        let (mut q, mut g) = (vec![0.0; heads * hd], vec![0.0; heads * hd]);
        split_query_gate(&packed, hd, &mut q, &mut g);
        assert_eq!(q, [0., 1., 2., 3., 8., 9., 10., 11., 16., 17., 18., 19.]);
        assert_eq!(g, [4., 5., 6., 7., 12., 13., 14., 15., 20., 21., 22., 23.]);
    }

    #[test]
    fn the_output_gate_is_a_sigmoid() {
        let (mut a, g) = (data(37, 1), data(37, 2));
        let want: Vec<f64> = a
            .iter()
            .zip(&g)
            .map(|(&a, &g)| f64::from(a) / (1.0 + (-f64::from(g)).exp()))
            .collect();
        apply_output_gate(&mut a, &g);
        for (got, want) in a.iter().zip(want) {
            assert!((f64::from(*got) - want).abs() < 1e-6);
        }
    }

    #[test]
    fn only_the_turning_part_of_a_head_rotates() {
        let (hd, rd, p) = (32, 12, 7);
        let table = imrope_text_table(10_000.0, rd, [2, 2, 2, 0], 8).unwrap();
        let cs = &table[p * rd..(p + 1) * rd];
        let x = data(hd, 3);
        let mut y = x.clone();
        rotate_partial(&mut y, cs);
        assert_eq!(&y[rd..], &x[rd..]);
        for i in 0..rd / 2 {
            let (a, b) = (f64::from(x[i]), f64::from(x[i + rd / 2]));
            let (c, s) = (f64::from(cs[2 * i]), f64::from(cs[2 * i + 1]));
            assert!((f64::from(y[i]) - (a * c - b * s)).abs() < 1e-6);
            assert!((f64::from(y[i + rd / 2]) - (a * s + b * c)).abs() < 1e-6);
        }
    }

    #[test]
    fn nothing_here_allocates() {
        let packed = data(48, 4);
        let (mut q, mut g, mut head) = (vec![0.0; 24], vec![0.0; 24], data(32, 5));
        let cs = imrope_text_table(10_000.0, 12, [2, 2, 2, 0], 4).unwrap();
        let n = allocations(|| {
            split_query_gate(&packed, 8, &mut q, &mut g);
            apply_output_gate(&mut q, &g);
            rotate_partial(&mut head, &cs[12..24]);
        });
        assert_eq!(n, 0);
    }
}
