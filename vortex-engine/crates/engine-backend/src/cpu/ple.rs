//! Qwen4's n-gram embeddings (PLE), added to the residual streams in one layer (llama.cpp
//! b13132, `llm_graph_input_qwen4exp_ple::set_input` and `build_ple` in `qwen4exp.cpp`).
//!
//! For one token of one sequence:
//!
//! 1. [`ple_rows`]: the token and its `ngram - 1` predecessors are hashed into one row of the
//!    `per_layer_token_embd` table per head; the caller gathers those rows (times the table's
//!    scale, if it has one) into `emb`, head after head.
//! 2. The caller computes `key = W_key emb` (`streams * hidden`) and `value = W_value emb`
//!    (`hidden`). [`ple_gate`]: the key and the residual streams (the query) are each
//!    RMS-normalised stream by stream with `[hidden, streams]` weights; stream `s` gets the
//!    gate `sigmoid(sign(d) sqrt(max(|d|, 1e-6)))` with `d = key_s . query_s / sqrt(hidden)`,
//!    and `gated_s = value * gate_s`; `gated` is normalised again, into `normalized`.
//! 3. [`ple_conv`]: a causal depthwise convolution of `normalized`, dilated by the n-gram
//!    size, reading each channel's history; then `silu`.
//! 4. [`ple_finish`]: the residual streams gain `gated + conv`.

use super::ops::{Ops, rms_norm_in_place, sigmoid, silu};

/// llama.cpp's `LLAMA_MAX_PLE_NGRAM`; the configuration reader refuses more.
const MAX_NGRAM: usize = 8;

/// How tokens are hashed into rows.
pub(crate) struct PleHash<'a> {
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub eos: u32,
    /// One per position of the window, the token's own first.
    pub multipliers: &'a [u64],
    /// One per head: the first row of the head's part of the table.
    pub offsets: &'a [u32],
    /// One per head: the rows of the head's part of the table.
    pub vocab_sizes: &'a [u32],
}

/// The table row of every head for `token`, whose predecessors are `prev` (oldest first,
/// `ngram - 1` of them; `None` where there is none: before the sequence's start, or not
/// cached).
///
/// An EOS among the predecessors, or a missing one, cuts the window there: it and every older
/// position read as EOS. The token's own EOS does not cut its window. Heads come in groups of
/// `heads_per_ngram`, for n-grams of 2, 3, ... `ngram` tokens; an n-gram's hash is the XOR of
/// `token_j * multiplier_j` (wrapping, in 64 bits) and head `h` takes row
/// `hash % vocab_sizes[h] + offsets[h]`.
pub(crate) fn ple_rows(h: &PleHash<'_>, token: u32, prev: &[Option<u32>], rows: &mut [u32]) {
    let n_prev = h.ngram - 1;
    debug_assert!(h.ngram <= MAX_NGRAM && prev.len() == n_prev);
    debug_assert_eq!(rows.len(), n_prev * h.heads_per_ngram);
    let mut ctx = [0u64; MAX_NGRAM];
    ctx[0] = u64::from(token);
    let mut cut = false;
    for (s, c) in ctx.iter_mut().enumerate().take(h.ngram).skip(1) {
        let t = if cut { None } else { prev[n_prev - s] };
        cut = cut || t.is_none_or(|t| t == h.eos);
        *c = u64::from(if cut { h.eos } else { t.unwrap_or(h.eos) });
    }
    for n in 2..=h.ngram {
        let mut mixed = ctx[0].wrapping_mul(h.multipliers[0]);
        for (c, m) in ctx[1..n].iter().zip(&h.multipliers[1..n]) {
            mixed ^= c.wrapping_mul(*m);
        }
        let base = (n - 2) * h.heads_per_ngram;
        for (head, row) in rows
            .iter_mut()
            .enumerate()
            .skip(base)
            .take(h.heads_per_ngram)
        {
            // llama.cpp stores the row as an `int32_t`.
            *row = (mixed % u64::from(h.vocab_sizes[head]) + u64::from(h.offsets[head])) as u32;
        }
    }
}

/// Sizes of the PLE layer's streams.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PleShape {
    pub streams: usize,
    pub hidden: usize,
    pub eps: f32,
}

/// The three `[hidden, streams]` norm weights.
pub(crate) struct PleNorms<'a> {
    pub key: &'a [f32],
    pub query: &'a [f32],
    pub conv: &'a [f32],
}

/// Buffers of [`ple_gate`], each `streams * hidden`.
pub(crate) struct PleBufs<'a> {
    /// In: `W_key emb`. Out: normalised.
    pub key: &'a mut [f32],
    /// Scratch: the normalised residual streams.
    pub query: &'a mut [f32],
    /// Out: `value * gate`, stream by stream.
    pub gated: &'a mut [f32],
    /// Out: `gated` normalised, the convolution's input.
    pub normalized: &'a mut [f32],
}

fn grouped_norm(ops: &Ops, shape: &PleShape, x: &mut [f32], w: &[f32]) {
    for (row, ws) in x
        .chunks_exact_mut(shape.hidden)
        .zip(w.chunks_exact(shape.hidden))
    {
        rms_norm_in_place(ops, row, ws, shape.eps);
    }
}

/// Step 2: the gate of each stream, `gated` and `normalized`.
pub(crate) fn ple_gate(
    ops: &Ops,
    shape: &PleShape,
    norms: &PleNorms<'_>,
    residual: &[f32],
    value: &[f32],
    bufs: &mut PleBufs<'_>,
) {
    let hidden = shape.hidden;
    debug_assert_eq!(residual.len(), shape.streams * hidden);
    debug_assert_eq!(value.len(), hidden);
    grouped_norm(ops, shape, bufs.key, norms.key);
    bufs.query.copy_from_slice(residual);
    grouped_norm(ops, shape, bufs.query, norms.query);
    let inv = 1.0 / (hidden as f32).sqrt();
    for s in 0..shape.streams {
        let row = s * hidden..(s + 1) * hidden;
        let d = (ops.dot)(&bufs.key[row.clone()], &bufs.query[row.clone()]) * inv;
        let sign = if d > 0.0 {
            1.0
        } else if d < 0.0 {
            -1.0
        } else {
            0.0
        };
        let gate = sigmoid(sign * d.abs().max(1e-6).sqrt());
        for (g, v) in bufs.gated[row].iter_mut().zip(value) {
            *g = v * gate;
        }
    }
    bufs.normalized.copy_from_slice(bufs.gated);
    grouped_norm(ops, shape, bufs.normalized, norms.conv);
}

/// The convolution of step 3.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PleConv {
    pub kernel: usize,
    /// The n-gram size.
    pub dilation: usize,
}

impl PleConv {
    /// Inputs each channel remembers: `(kernel - 1) * dilation`.
    pub fn history(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }
}

/// Step 3: `out[c] = silu(sum_k w[c][k] x_c(t - (kernel - 1 - k) * dilation))`, reading the
/// past from `history` (`history()` inputs per channel, oldest first, channel after channel),
/// which then moves on by one token. `w` holds `kernel` taps per channel.
pub(crate) fn ple_conv(conv: &PleConv, w: &[f32], x: &[f32], history: &mut [f32], out: &mut [f32]) {
    let hist = conv.history();
    let k = conv.kernel;
    debug_assert_eq!(w.len(), x.len() * k);
    debug_assert_eq!(history.len(), x.len() * hist);
    for (c, (xc, o)) in x.iter().zip(out.iter_mut()).enumerate() {
        let past = &mut history[c * hist..(c + 1) * hist];
        let taps = &w[c * k..(c + 1) * k];
        let mut sum = 0.0f32;
        for (tap, wt) in taps.iter().enumerate().take(k - 1) {
            sum += wt * past[tap * conv.dilation];
        }
        sum += taps[k - 1] * xc;
        *o = silu(sum);
        if hist > 0 {
            past.copy_within(1.., 0);
            past[hist - 1] = *xc;
        }
    }
}

/// Step 4: `residual += gated + conv`.
pub(crate) fn ple_finish(residual: &mut [f32], gated: &[f32], conv: &[f32]) {
    for ((r, g), c) in residual.iter_mut().zip(gated).zip(conv) {
        *r += g + c;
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

    const SMALL: PleHash<'static> = PleHash {
        ngram: 3,
        heads_per_ngram: 2,
        eos: 2,
        multipliers: &[3, 5, 7],
        offsets: &[0, 10, 21, 33],
        vocab_sizes: &[10, 11, 12, 13],
    };

    fn rows(token: u32, prev: [Option<u32>; 2]) -> [u32; 4] {
        let mut r = [0; 4];
        ple_rows(&SMALL, token, &prev, &mut r);
        r
    }

    #[test]
    fn rows_of_hand_worked_windows() {
        // Window [4, 9, 6]: bigram 4*3 ^ 9*5 = 33, trigram 33 ^ 6*7 = 11.
        assert_eq!(rows(4, [Some(6), Some(9)]), [3, 10, 32, 44]);
        // An EOS (2) just before the token cuts the window there: [4, 2, 2].
        // Bigram 12 ^ 10 = 6, trigram 6 ^ 14 = 8.
        assert_eq!(rows(4, [Some(6), Some(2)]), [6, 16, 29, 41]);
        // A missing predecessor reads as EOS: [4, 9, 2]; trigram 33 ^ 14 = 47.
        assert_eq!(rows(4, [None, Some(9)]), [3, 10, 32, 41]);
        // A missing nearer one cuts the older one too: [4, 2, 2].
        assert_eq!(rows(4, [Some(6), None]), [6, 16, 29, 41]);
        // The token's own EOS does not cut its window: [2, 9, 6].
        // Bigram 6 ^ 45 = 43, trigram 43 ^ 42 = 1.
        assert_eq!(rows(2, [Some(6), Some(9)]), [3, 20, 22, 34]);
    }

    #[test]
    fn hashes_wrap_in_64_bits() {
        let m = [
            0x9E37_79B9_7F4A_7C15u64,
            0xC2B2_AE3D_27D4_EB4F,
            0x1656_67B1_9E37_79F9,
        ];
        let h = PleHash {
            ngram: 3,
            heads_per_ngram: 1,
            eos: 151_645,
            multipliers: &m,
            offsets: &[0, 1_000_003],
            vocab_sizes: &[1_000_003, 999_983],
        };
        let (t, p1, p2) = (248_000u32, 17u32, 99_999u32);
        let mut r = [0; 2];
        ple_rows(&h, t, &[Some(p2), Some(p1)], &mut r);
        let w = |a: u32, b: u64| (u128::from(a) * u128::from(b)) as u64;
        let bigram = w(t, m[0]) ^ w(p1, m[1]);
        let trigram = bigram ^ w(p2, m[2]);
        assert_eq!(r[0] as u64, bigram % 1_000_003);
        assert_eq!(r[1] as u64, trigram % 999_983 + 1_000_003);
    }

    const SHAPE: PleShape = PleShape {
        streams: 4,
        hidden: 16,
        eps: 1e-6,
    };

    fn reference_gate(
        norms: &PleNorms<'_>,
        key: &[f32],
        residual: &[f32],
        value: &[f32],
    ) -> (Vec<f64>, Vec<f64>) {
        let (hc, hd) = (SHAPE.streams, SHAPE.hidden);
        let f = |v: &f32| f64::from(*v);
        let norm = |x: &[f64], w: &[f32]| -> Vec<f64> {
            let mut y = vec![0.0; x.len()];
            for s in 0..hc {
                let row = &x[s * hd..(s + 1) * hd];
                let rms = (row.iter().map(|a| a * a).sum::<f64>() / hd as f64
                    + f64::from(SHAPE.eps))
                .sqrt();
                for i in 0..hd {
                    y[s * hd + i] = row[i] / rms * f(&w[s * hd + i]);
                }
            }
            y
        };
        let kn = norm(&key.iter().map(f).collect::<Vec<_>>(), norms.key);
        let qn = norm(&residual.iter().map(f).collect::<Vec<_>>(), norms.query);
        let mut gated = vec![0.0f64; hc * hd];
        for s in 0..hc {
            let d: f64 = (0..hd)
                .map(|i| kn[s * hd + i] * qn[s * hd + i])
                .sum::<f64>()
                / (hd as f64).sqrt();
            let g = 1.0 / (1.0 + (-(d.signum() * d.abs().max(1e-6).sqrt())).exp());
            let g = if d == 0.0 { 0.5 } else { g };
            for i in 0..hd {
                gated[s * hd + i] = f(&value[i]) * g;
            }
        }
        let normalized = norm(&gated, norms.conv);
        (gated, normalized)
    }

    struct Norms(Vec<f32>, Vec<f32>, Vec<f32>);

    fn norms() -> Norms {
        let n = SHAPE.streams * SHAPE.hidden;
        let w = |seed| data(n, seed).iter().map(|x| 1.0 + 0.3 * x).collect();
        Norms(w(1), w(2), w(3))
    }

    fn gate(
        ops: &Ops,
        n: &Norms,
        key: &[f32],
        residual: &[f32],
        value: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let len = SHAPE.streams * SHAPE.hidden;
        let (mut k, mut q) = (key.to_vec(), vec![0.0; len]);
        let (mut g, mut nz) = (vec![0.0; len], vec![0.0; len]);
        let norms = PleNorms {
            key: &n.0,
            query: &n.1,
            conv: &n.2,
        };
        let mut bufs = PleBufs {
            key: &mut k,
            query: &mut q,
            gated: &mut g,
            normalized: &mut nz,
        };
        ple_gate(ops, &SHAPE, &norms, residual, value, &mut bufs);
        (g, nz)
    }

    #[test]
    fn the_gate_matches_the_reference() {
        let n = norms();
        let len = SHAPE.streams * SHAPE.hidden;
        let (key, residual, value) = (data(len, 4), data(len, 5), data(SHAPE.hidden, 6));
        let refs = PleNorms {
            key: &n.0,
            query: &n.1,
            conv: &n.2,
        };
        let (want_g, want_n) = reference_gate(&refs, &key, &residual, &value);
        for level in [SimdLevel::Scalar, SimdLevel::best()] {
            let (g, nz) = gate(&Ops::for_level(level).unwrap(), &n, &key, &residual, &value);
            for (a, b) in g.iter().zip(&want_g).chain(nz.iter().zip(&want_n)) {
                assert!((f64::from(*a) - b).abs() < 1e-5, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn a_stream_with_no_signal_is_gated_by_one_half() {
        // Stream 2 of the residual is zero, so its query and its dot product are zero, and
        // sign(0) = 0 makes its gate sigmoid(0).
        let n = norms();
        let len = SHAPE.streams * SHAPE.hidden;
        let (key, mut residual, value) = (data(len, 7), data(len, 8), data(SHAPE.hidden, 9));
        residual[2 * SHAPE.hidden..3 * SHAPE.hidden].fill(0.0);
        let (g, _) = gate(
            &Ops::for_level(SimdLevel::Scalar).unwrap(),
            &n,
            &key,
            &residual,
            &value,
        );
        for i in 0..SHAPE.hidden {
            assert_eq!(g[2 * SHAPE.hidden + i], value[i] * 0.5);
        }
    }

    #[test]
    fn the_convolution_is_dilated_and_causal() {
        let conv = PleConv {
            kernel: 4,
            dilation: 3,
        };
        let ch = 5;
        let w = data(ch * 4, 10);
        let xs: Vec<Vec<f32>> = (0..14).map(|t| data(ch, 20 + t)).collect();
        let mut history = vec![0.0; ch * conv.history()];
        let mut got = Vec::new();
        for x in &xs {
            let mut out = vec![0.0; ch];
            ple_conv(&conv, &w, x, &mut history, &mut out);
            got.push(out);
        }
        for (t, out) in got.iter().enumerate() {
            for c in 0..ch {
                let mut sum = 0.0f64;
                for k in 0..4 {
                    let back = (3 - k) * 3;
                    if t >= back {
                        sum += f64::from(w[c * 4 + k]) * f64::from(xs[t - back][c]);
                    }
                }
                let want = sum / (1.0 + (-sum).exp());
                assert!((f64::from(out[c]) - want).abs() < 1e-6, "t {t} c {c}");
            }
        }
        // In two calls with the history carried over: the same bits.
        let mut history2 = vec![0.0; ch * conv.history()];
        for (t, x) in xs.iter().enumerate() {
            let mut out = vec![0.0; ch];
            ple_conv(&conv, &w, x, &mut history2, &mut out);
            assert_eq!(out, got[t]);
        }
        assert_eq!(history, history2);
    }

    #[test]
    fn the_streams_gain_both_parts() {
        let (mut r, g, c) = (data(8, 11), data(8, 12), data(8, 13));
        let before = r.clone();
        ple_finish(&mut r, &g, &c);
        for i in 0..8 {
            assert_eq!(r[i], before[i] + (g[i] + c[i]));
        }
    }

    #[test]
    fn a_token_allocates_nothing() {
        let n = norms();
        let ops = Ops::for_level(SimdLevel::best()).unwrap();
        let len = SHAPE.streams * SHAPE.hidden;
        let (mut key, residual, value) = (data(len, 14), data(len, 15), data(SHAPE.hidden, 16));
        let (mut q, mut g, mut nz) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
        let conv = PleConv {
            kernel: 4,
            dilation: 3,
        };
        let w = data(len * 4, 17);
        let (mut history, mut out, mut res) =
            (vec![0.0; len * 9], vec![0.0; len], residual.clone());
        let mut r = [0u32; 4];
        let count = allocations(|| {
            ple_rows(&SMALL, 4, &[Some(6), Some(9)], &mut r);
            let norms = PleNorms {
                key: &n.0,
                query: &n.1,
                conv: &n.2,
            };
            let mut bufs = PleBufs {
                key: &mut key,
                query: &mut q,
                gated: &mut g,
                normalized: &mut nz,
            };
            ple_gate(&ops, &SHAPE, &norms, &residual, &value, &mut bufs);
            ple_conv(&conv, &w, bufs.normalized, &mut history, &mut out);
            ple_finish(&mut res, bufs.gated, &out);
        });
        assert_eq!(count, 0);
    }
}
