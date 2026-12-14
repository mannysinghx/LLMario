//! Qwen4's linear attention, the gated delta net, one token at a time (llama.cpp b13132:
//! `build_layer_attn_linear` in `qwen4exp.cpp`, the `ggml_ssm_conv` and
//! `ggml_gated_delta_net` CPU kernels in `ggml-cpu/ops.cpp`).
//!
//! The caller does the matrix products (`wqkv`/`wqkv_gate` or `wqkv_z`, `ssm_beta`/`ssm_alpha`
//! or their concatenation, and `ssm_out`) and keeps each sequence's two states. For one token:
//!
//! 1. A causal convolution of width `conv_kernel` over the `qkv` channels, each channel with its
//!    own kernel, reading the channel's last `conv_kernel - 1` inputs from the convolution
//!    state; then `silu`.
//! 2. The result is split into the queries (`num_k_heads` heads), the keys (as many) and the
//!    values (`num_v_heads` heads), all `head_dim` wide. Queries and keys are L2-normalised:
//!    `x / sqrt(sum(x^2) + eps)`.
//! 3. Value head `h` reads query and key head `h % num_k_heads` (ggml's `iv1 % neq1`; not
//!    `h / (num_v_heads / num_k_heads)`). With `beta = sigmoid(b)` and
//!    `g = softplus(a + dt_bias) * A` (`A` is stored as `-exp(A_log)`), its state `S`
//!    (`head_dim` x `head_dim`) becomes `S * exp(g)`, then
//!    `S += k (beta (v - S^T k))^T`, and the head's output is `S^T q / sqrt(head_dim)`.
//! 4. Each output head is RMS-normalised, scaled by the shared `ssm_norm` weights and by
//!    `sigmoid(z)` (Qwen4 uses a sigmoid here where Qwen3.5 has `silu`).
//!
//! The state of one head is stored as ggml stores it, transposed: element `j * head_dim + i`
//! is `S[i][j]`, so each row is one column of `S` and every step reads contiguous memory.

use super::ops::{Ops, rms_norm_in_place, sigmoid, silu, softplus};

/// The sizes of one delta-net layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DeltaNetShape {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    /// Width of every query, key and value head, and the side of each head's state.
    pub head_dim: usize,
    pub conv_kernel: usize,
    /// The epsilon of the L2 and RMS norms (the model's RMS-norm epsilon).
    pub eps: f32,
}

impl DeltaNetShape {
    /// Channels of the convolution: queries, keys and values.
    pub fn conv_channels(&self) -> usize {
        2 * self.num_k_heads * self.head_dim + self.num_v_heads * self.head_dim
    }

    /// Floats of a sequence's convolution state.
    pub fn conv_state_len(&self) -> usize {
        (self.conv_kernel - 1) * self.conv_channels()
    }

    /// Floats of a sequence's recurrent state.
    pub fn state_len(&self) -> usize {
        self.num_v_heads * self.head_dim * self.head_dim
    }

    /// Width of the output (and of `z`).
    pub fn value_dim(&self) -> usize {
        self.num_v_heads * self.head_dim
    }
}

/// The layer's weights that are not matrices.
pub(crate) struct DeltaNetWeights<'a> {
    /// `ssm_conv1d`: `conv_kernel` taps per channel, channel after channel.
    pub conv: &'a [f32],
    /// `ssm_dt.bias`, one per value head.
    pub dt_bias: &'a [f32],
    /// `ssm_a`, one per value head.
    pub a: &'a [f32],
    /// `ssm_norm`, `head_dim` weights shared by the heads.
    pub norm: &'a [f32],
}

/// One token's projections.
pub(crate) struct DeltaNetInput<'a> {
    /// The convolution's input, `conv_channels` wide.
    pub qkv: &'a [f32],
    /// The output gate, `value_dim` wide.
    pub z: &'a [f32],
    /// Before the sigmoid, one per value head.
    pub beta: &'a [f32],
    /// Before the bias and softplus, one per value head.
    pub alpha: &'a [f32],
}

/// One sequence's states, carried from token to token.
pub(crate) struct DeltaNetState<'a> {
    /// The last `conv_kernel - 1` inputs of each channel, oldest first, channel after channel.
    pub conv: &'a mut [f32],
    /// `num_v_heads` states, each `head_dim * head_dim`.
    pub ssm: &'a mut [f32],
}

/// Runs one token. `conv_out` is scratch of `conv_channels` floats, `delta` of `head_dim`;
/// `out` receives `value_dim` floats, ready for `ssm_out`.
pub(crate) fn delta_net_token(
    shape: &DeltaNetShape,
    ops: &Ops,
    w: &DeltaNetWeights<'_>,
    input: &DeltaNetInput<'_>,
    state: &mut DeltaNetState<'_>,
    scratch: (&mut [f32], &mut [f32]),
    out: &mut [f32],
) {
    let (conv_out, delta) = scratch;
    let channels = shape.conv_channels();
    let kern = shape.conv_kernel;
    let hist = kern - 1;
    let hd = shape.head_dim;
    debug_assert_eq!(input.qkv.len(), channels);
    debug_assert_eq!(w.conv.len(), channels * kern);
    debug_assert_eq!(state.conv.len(), shape.conv_state_len());
    debug_assert_eq!(state.ssm.len(), shape.state_len());
    debug_assert_eq!(out.len(), shape.value_dim());

    // 1. The convolution, summed tap by tap as ggml does, then the history moves on by one.
    for (c, (&x, o)) in input.qkv.iter().zip(conv_out.iter_mut()).enumerate() {
        let past = &mut state.conv[c * hist..(c + 1) * hist];
        let taps = &w.conv[c * kern..(c + 1) * kern];
        let mut sum = 0.0f32;
        for (p, t) in past.iter().zip(taps) {
            sum += p * t;
        }
        sum += x * taps[hist];
        *o = silu(sum);
        if hist > 0 {
            past.copy_within(1.., 0);
            past[hist - 1] = x;
        }
    }

    // 2. L2 norms of the query and key heads.
    let qk = 2 * shape.num_k_heads * hd;
    for head in conv_out[..qk].chunks_exact_mut(hd) {
        let scale = 1.0 / ((ops.sum_squares)(head) + shape.eps).sqrt();
        for x in head {
            *x *= scale;
        }
    }
    let (q, rest) = conv_out.split_at(shape.num_k_heads * hd);
    let (k, v) = rest.split_at(shape.num_k_heads * hd);

    // 3. The gated delta rule, head by head.
    let out_scale = 1.0 / (hd as f32).sqrt();
    for h in 0..shape.num_v_heads {
        let kh = h % shape.num_k_heads;
        let (qh, khd) = (&q[kh * hd..(kh + 1) * hd], &k[kh * hd..(kh + 1) * hd]);
        let vh = &v[h * hd..(h + 1) * hd];
        let beta = sigmoid(input.beta[h]);
        let decay = (softplus(input.alpha[h] + w.dt_bias[h]) * w.a[h]).exp();
        let s = &mut state.ssm[h * hd * hd..(h + 1) * hd * hd];
        for x in s.iter_mut() {
            *x *= decay;
        }
        for (j, d) in delta.iter_mut().enumerate() {
            *d = (vh[j] - (ops.dot)(&s[j * hd..(j + 1) * hd], khd)) * beta;
        }
        for (j, d) in delta.iter().enumerate() {
            (ops.axpy)(*d, khd, &mut s[j * hd..(j + 1) * hd]);
        }
        let oh = &mut out[h * hd..(h + 1) * hd];
        for (j, o) in oh.iter_mut().enumerate() {
            *o = (ops.dot)(&s[j * hd..(j + 1) * hd], qh) * out_scale;
        }
        // 4. The gated output norm.
        rms_norm_in_place(ops, oh, w.norm, shape.eps);
        for (o, z) in oh.iter_mut().zip(&input.z[h * hd..(h + 1) * hd]) {
            *o *= sigmoid(*z);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc_count::allocations;
    use crate::cpu::ops::SimdLevel;

    fn data(n: usize, seed: u64, range: f64) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (((x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * range) as f32
            })
            .collect()
    }

    const SHAPE: DeltaNetShape = DeltaNetShape {
        num_k_heads: 2,
        num_v_heads: 6,
        head_dim: 8,
        conv_kernel: 4,
        eps: 1e-6,
    };

    struct Layer {
        conv: Vec<f32>,
        dt_bias: Vec<f32>,
        a: Vec<f32>,
        norm: Vec<f32>,
    }

    fn layer(s: &DeltaNetShape) -> Layer {
        Layer {
            conv: data(s.conv_channels() * s.conv_kernel, 1, 0.8),
            dt_bias: data(s.num_v_heads, 2, 1.0),
            // -exp(A_log): negative, so that the state decays.
            a: data(s.num_v_heads, 3, 1.0)
                .iter()
                .map(|x| -x.exp())
                .collect(),
            norm: data(s.head_dim, 4, 1.0)
                .iter()
                .map(|x| 1.0 + 0.3 * x)
                .collect(),
        }
    }

    struct Token {
        qkv: Vec<f32>,
        z: Vec<f32>,
        beta: Vec<f32>,
        alpha: Vec<f32>,
    }

    fn tokens(s: &DeltaNetShape, n: usize) -> Vec<Token> {
        (0..n as u64)
            .map(|t| Token {
                qkv: data(s.conv_channels(), 10 + 4 * t, 1.5),
                z: data(s.value_dim(), 11 + 4 * t, 2.0),
                beta: data(s.num_v_heads, 12 + 4 * t, 2.0),
                alpha: data(s.num_v_heads, 13 + 4 * t, 2.0),
            })
            .collect()
    }

    /// The same steps in `f64`, written from llama.cpp's graph with the state kept untransposed
    /// (`s[h][i][j]` is `S[i][j]`) and value head `h` reading key head `h % num_k_heads`.
    fn reference(s: &DeltaNetShape, l: &Layer, toks: &[Token]) -> Vec<Vec<f64>> {
        let (hd, nk, nv, kern) = (s.head_dim, s.num_k_heads, s.num_v_heads, s.conv_kernel);
        let ch = s.conv_channels();
        let eps = f64::from(s.eps);
        let f = |x: &f32| f64::from(*x);
        let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
        let mut inputs: Vec<Vec<f64>> = Vec::new();
        let mut state = vec![vec![vec![0.0f64; hd]; hd]; nv];
        let mut outs = Vec::new();
        for (t, tok) in toks.iter().enumerate() {
            inputs.push(tok.qkv.iter().map(f).collect());
            // Causal convolution with zeros before the first token.
            let mut x = vec![0.0f64; ch];
            for (c, xc) in x.iter_mut().enumerate() {
                let mut sum = 0.0;
                for tap in 0..kern {
                    let back = kern - 1 - tap;
                    if t >= back {
                        sum += inputs[t - back][c] * f(&l.conv[c * kern + tap]);
                    }
                }
                *xc = sum * sig(sum);
            }
            let l2 = |v: &[f64]| {
                let n = (v.iter().map(|a| a * a).sum::<f64>() + eps).sqrt();
                v.iter().map(|a| a / n).collect::<Vec<f64>>()
            };
            let q: Vec<Vec<f64>> = (0..nk).map(|h| l2(&x[h * hd..(h + 1) * hd])).collect();
            let k: Vec<Vec<f64>> = (0..nk)
                .map(|h| l2(&x[(nk + h) * hd..(nk + h + 1) * hd]))
                .collect();
            let v0 = 2 * nk * hd;
            let mut out = vec![0.0f64; nv * hd];
            for h in 0..nv {
                let (qh, kh) = (&q[h % nk], &k[h % nk]);
                let vh = &x[v0 + h * hd..v0 + (h + 1) * hd];
                let beta = sig(f(&tok.beta[h]));
                let pre = f(&tok.alpha[h]) + f(&l.dt_bias[h]);
                let sp = if pre > 20.0 { pre } else { pre.exp().ln_1p() };
                let decay = (sp * f(&l.a[h])).exp();
                let st = &mut state[h];
                for row in st.iter_mut() {
                    for e in row.iter_mut() {
                        *e *= decay;
                    }
                }
                let delta: Vec<f64> = (0..hd)
                    .map(|j| (vh[j] - (0..hd).map(|i| st[i][j] * kh[i]).sum::<f64>()) * beta)
                    .collect();
                for i in 0..hd {
                    for j in 0..hd {
                        st[i][j] += kh[i] * delta[j];
                    }
                }
                let o: Vec<f64> = (0..hd)
                    .map(|j| (0..hd).map(|i| st[i][j] * qh[i]).sum::<f64>() / (hd as f64).sqrt())
                    .collect();
                let rms = (o.iter().map(|a| a * a).sum::<f64>() / hd as f64 + eps).sqrt();
                for j in 0..hd {
                    out[h * hd + j] = o[j] / rms * f(&l.norm[j]) * sig(f(&tok.z[h * hd + j]));
                }
            }
            outs.push(out);
        }
        outs
    }

    fn run(
        s: &DeltaNetShape,
        ops: &Ops,
        l: &Layer,
        toks: &[Token],
        conv: &mut [f32],
        ssm: &mut [f32],
    ) -> Vec<Vec<f32>> {
        let w = DeltaNetWeights {
            conv: &l.conv,
            dt_bias: &l.dt_bias,
            a: &l.a,
            norm: &l.norm,
        };
        let (mut conv_out, mut delta) = (vec![0.0; s.conv_channels()], vec![0.0; s.head_dim]);
        toks.iter()
            .map(|tok| {
                let mut out = vec![0.0; s.value_dim()];
                let input = DeltaNetInput {
                    qkv: &tok.qkv,
                    z: &tok.z,
                    beta: &tok.beta,
                    alpha: &tok.alpha,
                };
                let mut state = DeltaNetState {
                    conv: &mut *conv,
                    ssm: &mut *ssm,
                };
                delta_net_token(
                    s,
                    ops,
                    &w,
                    &input,
                    &mut state,
                    (&mut conv_out, &mut delta),
                    &mut out,
                );
                out
            })
            .collect()
    }

    fn levels() -> Vec<Ops> {
        [SimdLevel::Scalar, SimdLevel::best()]
            .into_iter()
            .filter_map(Ops::for_level)
            .collect()
    }

    #[test]
    fn tokens_match_the_reference() {
        let l = layer(&SHAPE);
        let toks = tokens(&SHAPE, 9);
        let want = reference(&SHAPE, &l, &toks);
        for ops in levels() {
            let mut conv = vec![0.0; SHAPE.conv_state_len()];
            let mut ssm = vec![0.0; SHAPE.state_len()];
            let got = run(&SHAPE, &ops, &l, &toks, &mut conv, &mut ssm);
            for (t, (g, w)) in got.iter().zip(&want).enumerate() {
                for (i, (g, w)) in g.iter().zip(w).enumerate() {
                    assert!(
                        (f64::from(*g) - w).abs() < 1e-5,
                        "token {t} [{i}]: {g} vs {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn value_heads_read_key_heads_round_robin() {
        // With one key head per value head the mapping is trivially right; with 3 key heads and
        // 6 value heads, value head 4 must read key head 1 (4 % 3), not 2 (4 / 2).
        let s = DeltaNetShape {
            num_k_heads: 3,
            ..SHAPE
        };
        let l = layer(&s);
        let toks = tokens(&s, 4);
        let want = reference(&s, &l, &toks);
        let ops = Ops::for_level(SimdLevel::Scalar).unwrap();
        let mut conv = vec![0.0; s.conv_state_len()];
        let mut ssm = vec![0.0; s.state_len()];
        let got = run(&s, &ops, &l, &toks, &mut conv, &mut ssm);
        for (g, w) in got.iter().flatten().zip(want.iter().flatten()) {
            assert!((f64::from(*g) - w).abs() < 1e-5);
        }
    }

    #[test]
    fn the_states_carry_the_sequence_across_calls() {
        // A prompt run in chunks of 3, 1 and 5 tokens equals the same prompt in one go,
        // bit for bit: the states are the whole memory of the sequence.
        let l = layer(&SHAPE);
        let toks = tokens(&SHAPE, 9);
        let ops = Ops::for_level(SimdLevel::best()).unwrap();
        let mut conv = vec![0.0; SHAPE.conv_state_len()];
        let mut ssm = vec![0.0; SHAPE.state_len()];
        let whole = run(&SHAPE, &ops, &l, &toks, &mut conv, &mut ssm);
        let (mut conv2, mut ssm2) = (vec![0.0; conv.len()], vec![0.0; ssm.len()]);
        let mut parts = Vec::new();
        for range in [0..3, 3..4, 4..9] {
            parts.extend(run(&SHAPE, &ops, &l, &toks[range], &mut conv2, &mut ssm2));
        }
        assert_eq!(whole, parts);
        assert_eq!((conv, ssm), (conv2, ssm2));
    }

    #[test]
    fn a_token_allocates_nothing() {
        let l = layer(&SHAPE);
        let toks = tokens(&SHAPE, 1);
        let ops = Ops::for_level(SimdLevel::best()).unwrap();
        let w = DeltaNetWeights {
            conv: &l.conv,
            dt_bias: &l.dt_bias,
            a: &l.a,
            norm: &l.norm,
        };
        let input = DeltaNetInput {
            qkv: &toks[0].qkv,
            z: &toks[0].z,
            beta: &toks[0].beta,
            alpha: &toks[0].alpha,
        };
        let (mut conv, mut ssm) = (
            vec![0.0; SHAPE.conv_state_len()],
            vec![0.0; SHAPE.state_len()],
        );
        let (mut conv_out, mut delta) = (vec![0.0; SHAPE.conv_channels()], vec![0.0; 8]);
        let mut out = vec![0.0; SHAPE.value_dim()];
        let n = allocations(|| {
            let mut state = DeltaNetState {
                conv: &mut conv,
                ssm: &mut ssm,
            };
            delta_net_token(
                &SHAPE,
                &ops,
                &w,
                &input,
                &mut state,
                (&mut conv_out, &mut delta),
                &mut out,
            );
        });
        assert_eq!(n, 0);
    }
}
