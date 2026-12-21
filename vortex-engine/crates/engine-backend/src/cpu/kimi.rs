//! Kimi Linear 48B. KDA keeps a per-channel decay and a value-by-key
//! matrix per head. MLA attends directly to a compressed 512+64 latent.
use super::{Pass, decode_kv, encode_kv, matmul, ops};
use crate::{
    BackendOptions,
    model::{Kimi, KimiAttention, ModelWeights},
    state_slots::SlotBook,
};
use engine_core::{EngineError, Result};
use engine_proto::ExecutionBatch;

const D: usize = 128;
const WIDTH: usize = 4096;
const HISTORY: usize = WIDTH * 9;
const LAYER: usize = HISTORY + WIDTH * D;
const SLOT: usize = 20 * LAYER;

pub(super) struct State {
    pub(super) book: SlotBook,
    data: Vec<f32>,
}
impl State {
    pub(super) fn new(weights: &ModelWeights, opts: &BackendOptions) -> Result<Self> {
        let book = SlotBook::for_model(weights, opts)?
            .ok_or_else(|| EngineError::Config("missing Kimi state slots".into()))?;
        Ok(Self {
            book,
            data: vec![0.; SLOT * opts.state_slots],
        })
    }
    pub(super) fn start(&mut self, batch: &ExecutionBatch) -> Result<()> {
        self.book.check(batch)?;
        self.book.start(batch, |slot| {
            self.data[slot * SLOT..(slot + 1) * SLOT].fill(0.)
        });
        Ok(())
    }
}

fn convolve(x: &mut [f32], history: &mut [f32], taps: &[f32]) {
    for ((v, h), w) in x
        .iter_mut()
        .zip(history.chunks_exact_mut(3))
        .zip(taps.chunks_exact(4))
    {
        let raw = *v;
        *v = ops::silu(h[0] * w[0] + h[1] * w[1] + h[2] * w[2] + raw * w[3]);
        h[0] = h[1];
        h[1] = h[2];
        h[2] = raw;
    }
}

fn delta(
    ops: &ops::Ops,
    state: &mut [f32],
    [q, k, v]: [&[f32]; 3],
    decay: &[f32],
    beta: f32,
    out: &mut [f32],
) {
    let scale = 1.0 / (q.len() as f32).sqrt();
    for ((row, &value), y) in state.chunks_exact_mut(q.len()).zip(v).zip(out) {
        for (x, d) in row.iter_mut().zip(decay) {
            *x *= d;
        }
        let error = (value - (ops.dot)(row, k)) * beta;
        (ops.axpy)(error, k, row);
        *y = (ops.dot)(row, q) * scale;
    }
}

impl Pass<'_> {
    pub(super) fn kimi(&mut self, m: &Kimi) -> Result<()> {
        let (s, w, ops, t) = (&mut self.s, self.weights, self.ops, self.batch.num_tokens());
        let eps = w.config().rms_norm_eps;
        let x = &s.n[..t * 2304];
        let out = &mut s.attn[..t * WIDTH];
        let mut mm = |a, b: &[f32], c: &mut [f32]| {
            matmul(self.workers, ops, w, a, b, c, &mut s.row, s.row_len)
        };
        match &m.attention {
            KimiAttention::Kda {
                index,
                qkv,
                conv,
                f,
                g,
                beta,
                a,
                dt,
                norm,
            } => {
                let state = s
                    .kimi
                    .as_mut()
                    .ok_or_else(|| EngineError::Config("missing KDA state".into()))?;
                let size = t * WIDTH;
                let (all_q, rest) = s.q.split_at_mut(size);
                let (all_k, rest) = rest.split_at_mut(size);
                let (all_v, rest) = rest.split_at_mut(size);
                let betas = &mut rest[..t * 32];
                mm(&qkv[0], x, all_q)?;
                mm(&qkv[1], x, all_k)?;
                mm(&qkv[2], x, all_v)?;
                mm(beta, x, betas)?;
                let temp = &mut s.k[..t * D];
                let decay = &mut s.gate[..size];
                let gate = &mut s.up[..size];
                mm(&f[0], x, temp)?;
                mm(&f[1], temp, decay)?;
                mm(&g[0], x, temp)?;
                mm(&g[1], temp, gate)?;
                for i in 0..t {
                    let base = state.book.token_slot()[i] as usize * SLOT + index * LAYER;
                    let (history, ssm) = state.data[base..base + LAYER].split_at_mut(HISTORY);
                    let r = i * WIDTH..(i + 1) * WIDTH;
                    let (q, k, v) = (
                        &mut all_q[r.clone()],
                        &mut all_k[r.clone()],
                        &mut all_v[r.clone()],
                    );
                    for ((z, h), taps) in [&mut *q, &mut *k, &mut *v]
                        .into_iter()
                        .zip(history.chunks_exact_mut(3 * WIDTH))
                        .zip(conv)
                    {
                        convolve(z, h, taps);
                    }
                    for (h, head) in ssm.chunks_exact_mut(D * D).enumerate() {
                        let j = h * D..(h + 1) * D;
                        let u = i * WIDTH + h * D..i * WIDTH + (h + 1) * D;
                        for z in [&mut q[j.clone()], &mut k[j.clone()]] {
                            let scale = 1. / ((ops.sum_squares)(z) + eps).sqrt();
                            for z in z {
                                *z *= scale;
                            }
                        }
                        let d = &mut decay[u.clone()];
                        for (z, b) in d.iter_mut().zip(&dt[j.clone()]) {
                            *z = (a[h] * ops::softplus(*z + b)).exp();
                        }
                        let y = &mut out[u.clone()];
                        delta(
                            ops,
                            head,
                            [&q[j.clone()], &k[j.clone()], &v[j]],
                            d,
                            ops::sigmoid(betas[i * 32 + h]),
                            y,
                        );
                        ops::rms_norm_in_place(ops, y, norm, eps);
                        for (z, g) in y.iter_mut().zip(&gate[u]) {
                            *z *= ops::sigmoid(*g);
                        }
                    }
                }
            }
            KimiAttention::Mla {
                index,
                q,
                kv,
                norm,
                key,
                value,
            } => {
                let queries = &mut s.q[..t * 6144];
                mm(q, x, queries)?;
                mm(kv, x, &mut s.k[..t * 576])?;
                let layout = self.layout;
                let block = layout.block_tokens as usize;
                for (i, z) in s.k[..t * 576].chunks_exact_mut(576).enumerate() {
                    ops::rms_norm_in_place(ops, &mut z[..512], norm, eps);
                    let target = self.batch.slot_mapping[i] as usize;
                    encode_kv(layout.dtype, z, &mut s.kv_bytes);
                    self.pool.write(
                        (target / block) as u32,
                        layout.key_offset(*index, target % block),
                        &s.kv_bytes,
                    );
                }
                // Absorb each head's key expansion into the query. The trailing
                // 64 coordinates are shared across heads, without rotary encoding.
                let temp = &mut s.gate[..t * 128];
                let projected = &mut s.up[..t * 512];
                let latent = &mut s.v[..t * 512];
                for h in 0..32 {
                    for i in 0..t {
                        let start = i * 6144 + h * 192;
                        temp[i * 128..(i + 1) * 128].copy_from_slice(&queries[start..start + 128]);
                    }
                    mm(&key[h], temp, projected)?;
                    for i in 0..t {
                        let table = &self.batch.block_tables
                            [s.tables[i].0 as usize..s.tables[i].1 as usize];
                        let scores = &mut s.scores[..self.batch.positions[i] as usize + 1];
                        let start = i * 6144 + h * 192 + 128;
                        let y = &mut latent[i * 512..(i + 1) * 512];
                        y.fill(0.);
                        for pass in 0..2 {
                            for (pos, score) in scores.iter_mut().enumerate() {
                                self.pool.read(
                                    table[pos / block],
                                    layout.key_offset(*index, pos % block),
                                    &mut s.kv_bytes,
                                );
                                let z = &mut s.kv_head[..576];
                                decode_kv(layout.dtype, &s.kv_bytes, z);
                                if pass == 0 {
                                    *score =
                                        ((ops.dot)(&projected[i * 512..(i + 1) * 512], &z[..512])
                                            + (ops.dot)(&queries[start..start + 64], &z[512..]))
                                            / 192f32.sqrt();
                                } else {
                                    (ops.axpy)(*score, &z[..512], y);
                                }
                            }
                            if pass == 0 {
                                ops::softmax(scores);
                            }
                        }
                    }
                    mm(&value[h], latent, temp)?;
                    for i in 0..t {
                        let start = i * WIDTH + h * 128;
                        out[start..start + 128].copy_from_slice(&temp[i * 128..(i + 1) * 128]);
                    }
                }
            }
        }
        mm(&m.out, out, &mut s.proj[..t * 2304])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decay_is_per_key_and_applied_before_prediction() {
        let ops = ops::Ops::for_level(ops::SimdLevel::Scalar).unwrap();
        let mut state = [2., 4., 6., 8.];
        let mut out = [0.; 2];
        delta(
            &ops,
            &mut state,
            [&[1., 1.], &[1., 0.], &[5., 1.]],
            &[0.5, 0.25],
            0.5,
            &mut out,
        );
        assert_eq!(state, [3., 1., 2., 2.]);
        assert_eq!(out, [4. / 2f32.sqrt(); 2]);
    }

    #[test]
    fn convolution_keeps_raw_chronological_history() {
        let mut history = [1., 2., 3.];
        let mut x = [4.];
        convolve(&mut x, &mut history, &[4., 3., 2., 1.]);
        assert_eq!(history, [2., 3., 4.]);
        assert_eq!(x, [ops::silu(20.)]);
    }
}
