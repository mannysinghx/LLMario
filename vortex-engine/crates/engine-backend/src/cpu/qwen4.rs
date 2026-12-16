//! Qwen4 on the CPU: each sequence's recurrent state, kept in slots the batch names
//! (`ExecutionBatch::state_slots`), and the passes of Qwen4's blocks over a batch (the
//! hyper-connection mixes, the gated delta net, the n-gram embeddings). The arithmetic of one
//! token is in `delta_net.rs`, `hyper.rs` and `ple.rs`.
//!
//! # State slots
//!
//! A slot holds one sequence's state: for every delta-net layer its convolution tail and its
//! `num_v_heads` states, and the n-gram embeddings' convolution tail. All of it is allocated
//! when the backend is built. Which row may use which slot, and the slots' last tokens for the
//! n-gram hash, are kept by [`SlotBook`] (`state_slots.rs`), as on Metal.
//!
//! The tokens of a batch are taken one after another for the recurrent steps (the
//! convolutions and the delta rule), in batch order, which is each sequence's position order;
//! the matrix products are shared out between the threads as for every model.

use super::delta_net::{
    DeltaNetInput, DeltaNetShape, DeltaNetState, DeltaNetWeights, delta_net_token,
};
use super::hyper::{hc_combine, hc_down_finish, hc_expand, hc_mixed, hc_norm};
use super::ops::{Ops, sigmoid};
use super::ple::{PleBufs, PleConv, PleNorms, PleShape, ple_conv, ple_finish, ple_gate};
use super::{Pass, matmul};
use crate::BackendOptions;
use crate::dequant::dequantize_row;
use crate::model::{DeltaNetBlock, HyperMix, Inject, ModelWeights, Pair, PleBlock};
use crate::state_slots::SlotBook;
use engine_core::Result;
use engine_core::qwen4::Qwen4Config;
use engine_proto::ExecutionBatch;

/// The n-gram embeddings' sizes.
struct PleSizes {
    ngram: usize,
    heads: usize,
    head_dim: usize,
    history: usize,
}

/// Qwen4's recurrent state, and every buffer its blocks work in. Sized for the backend's
/// largest batch when it is built.
pub(super) struct Recurrent {
    streams: usize,
    shape: DeltaNetShape,
    /// Floats of one delta-net layer's state in a slot: convolution, then the heads' states.
    layer_len: usize,
    delta_layers: usize,
    ple: Option<PleSizes>,
    /// Floats of one slot.
    slot_len: usize,
    state: Vec<f32>,
    /// Which row may use which slot, each token's slot, and the n-gram hash's windows.
    book: SlotBook,

    // Hyper-connection mixes.
    xn: Vec<f32>,
    down: Vec<f32>,
    lo: Vec<f32>,
    pub(super) inject: Vec<f32>,
    gate: Vec<f32>,
    // Gated attention: the packed query and gate, and the gate.
    pub(super) packed: Vec<f32>,
    pub(super) attn_gate: Vec<f32>,
    // The delta net.
    joined: Vec<f32>,
    qkv: Vec<f32>,
    z: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
    dn_out: Vec<f32>,
    conv_out: Vec<f32>,
    delta: Vec<f32>,
    // The n-gram embeddings.
    ple_rows: Vec<u32>,
    emb: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    query: Vec<f32>,
    gated: Vec<f32>,
    normalized: Vec<f32>,
    ple_conv_out: Vec<f32>,
}

impl Recurrent {
    /// The state and buffers for `weights` (a Qwen4 model), or `None` for a model without
    /// recurrent state. A Qwen4 model needs at least one state slot.
    pub(super) fn for_model(
        weights: &ModelWeights,
        opts: &BackendOptions,
    ) -> Result<Option<Recurrent>> {
        let (Some(book), Some(q)) = (SlotBook::for_model(weights, opts)?, &weights.config().qwen4)
        else {
            return Ok(None);
        };
        Ok(Some(Self::new(q, opts, book)))
    }

    fn new(q: &Qwen4Config, opts: &BackendOptions, book: SlotBook) -> Recurrent {
        let t = opts.max_batch_tokens;
        let slots = opts.state_slots;
        let hidden = q.hidden_size as usize;
        let streams = q.hc_streams as usize;
        let wide = streams * hidden;
        let rank = q.hc_low_rank as usize;
        let d = &q.delta_net;
        let shape = DeltaNetShape {
            num_k_heads: d.num_k_heads as usize,
            num_v_heads: d.num_v_heads as usize,
            head_dim: d.head_dim as usize,
            conv_kernel: d.conv_kernel as usize,
            eps: q.rms_norm_eps,
        };
        let (delta_layers, _) = q.trunk_mixers();
        let delta_layers = delta_layers as usize;
        let layer_len = shape.conv_state_len() + shape.state_len();
        let ple = q.ple.as_ref().map(|p| PleSizes {
            ngram: p.ngram_size as usize,
            heads: p.num_heads() as usize,
            head_dim: p.head_dim as usize,
            history: (p.conv_kernel as usize - 1) * p.ngram_size as usize,
        });
        let ple_len = ple.as_ref().map_or(0, |p| p.history * wide);
        let slot_len = delta_layers * layer_len + ple_len;
        let a = &q.attention;
        let q_dim = (a.num_heads * a.head_dim) as usize;
        let channels = shape.conv_channels();
        let value_dim = shape.value_dim();
        let nv = shape.num_v_heads;
        let (heads, ple_wide, ple_hidden) = match &ple {
            Some(p) => (p.heads, wide, hidden),
            None => (0, 0, 0),
        };
        Recurrent {
            streams,
            shape,
            layer_len,
            delta_layers,
            ple,
            slot_len,
            state: vec![0.0; slots * slot_len],
            book,
            xn: vec![0.0; t * wide],
            down: vec![0.0; t * (rank + streams)],
            lo: vec![0.0; t * rank],
            inject: vec![0.0; t * streams],
            gate: vec![0.0; t * wide],
            packed: vec![0.0; t * 2 * q_dim],
            attn_gate: vec![0.0; t * q_dim],
            joined: vec![0.0; t * (channels + value_dim).max(2 * nv)],
            qkv: vec![0.0; t * channels],
            z: vec![0.0; t * value_dim],
            beta: vec![0.0; t * nv],
            alpha: vec![0.0; t * nv],
            dn_out: vec![0.0; t * value_dim],
            conv_out: vec![0.0; channels],
            delta: vec![0.0; shape.head_dim],
            ple_rows: vec![0; t * heads],
            emb: vec![0.0; t * ple_hidden],
            key: vec![0.0; t * ple_wide],
            value: vec![0.0; t * ple_hidden],
            query: vec![0.0; ple_wide],
            gated: vec![0.0; t * ple_wide],
            normalized: vec![0.0; t * ple_wide],
            ple_conv_out: vec![0.0; ple_wide],
        }
    }

    /// The residual streams per token.
    pub(super) fn streams(&self) -> usize {
        self.streams
    }

    /// Checks the batch's state slots (see [`SlotBook::check`]).
    pub(super) fn check(&mut self, batch: &ExecutionBatch) -> Result<()> {
        self.book.check(batch)
    }

    /// Starts the batch [`check`](Self::check) accepted: slots whose first row is at position 0
    /// are cleared, each token's slot is noted, and the n-gram embeddings' rows are hashed (the
    /// token windows move on).
    pub(super) fn start(&mut self, batch: &ExecutionBatch) {
        let (state, len) = (&mut self.state, self.slot_len);
        self.book
            .start(batch, |s| state[s * len..(s + 1) * len].fill(0.0));
    }

    /// Hashes every token's n-gram embedding rows (`q` is the model's configuration), and
    /// returns them: each token's heads in turn, the rows the PLE layer will gather.
    pub(super) fn hash_ple(&mut self, q: &Qwen4Config, batch: &ExecutionBatch) -> &[u32] {
        self.book.hash_ple(q, batch, &mut self.ple_rows);
        let heads = self.ple.as_ref().map_or(0, |s| s.heads);
        &self.ple_rows[..batch.num_tokens() * heads]
    }

    /// The batch succeeded: its slots continue after its rows.
    pub(super) fn finish(&mut self) {
        self.book.finish();
    }

    /// The batch failed part-way: its slots have no state to continue.
    pub(super) fn abandon(&mut self, batch: &ExecutionBatch) {
        self.book.abandon(batch);
    }

    /// The streams of every token start as copies of its embedding, which is in `n`.
    pub(super) fn expand(&self, hidden: usize, tokens: usize, n: &[f32], x: &mut [f32]) {
        let wide = self.streams * hidden;
        for i in 0..tokens {
            hc_expand(
                &n[i * hidden..(i + 1) * hidden],
                &mut x[i * wide..(i + 1) * wide],
            );
        }
    }
}

fn recurrent(r: &mut Option<Recurrent>) -> Result<&mut Recurrent> {
    r.as_mut().ok_or_else(|| {
        super::fault("a Qwen4 block without Qwen4's state (the backend was built wrongly)".into())
    })
}

impl Pass<'_> {
    /// A hyper-connection mix of the streams of tokens `first..first + count`, into
    /// `s.n[..count * hidden]`, and (unless the mix has none) their injects into the state's
    /// `inject`.
    pub(super) fn hyper_mix(&mut self, h: &HyperMix, first: usize, count: usize) -> Result<()> {
        let (weights, ops) = (self.weights, self.ops);
        let workers = &mut *self.workers;
        let s = &mut *self.s;
        let r = recurrent(&mut s.rec)?;
        let cfg = weights.config();
        let hidden = cfg.hidden_size as usize;
        let streams = r.streams;
        let wide = streams * hidden;
        let rank = h.rank;
        let x = &s.x[first * wide..(first + count) * wide];
        for (xi, xn) in x
            .chunks_exact(wide)
            .zip(r.xn[..count * wide].chunks_exact_mut(wide))
        {
            hc_norm(ops, hidden, cfg.rms_norm_eps, xi, &h.norm, xn);
        }
        let down_rows = h.down.rows;
        matmul(
            workers,
            ops,
            weights,
            &h.down,
            &r.xn[..count * wide],
            &mut r.down[..count * down_rows],
            &mut s.row,
            s.row_len,
        )?;
        for i in 0..count {
            let d = &mut r.down[i * down_rows..(i + 1) * down_rows];
            hc_down_finish(d, rank, streams);
            r.lo[i * rank..(i + 1) * rank].copy_from_slice(&d[..rank]);
            if let Inject::InDown = h.inject {
                r.inject[i * streams..(i + 1) * streams].copy_from_slice(&d[rank..]);
            }
        }
        if let Inject::Separate(m) = &h.inject {
            matmul(
                workers,
                ops,
                weights,
                m,
                &r.xn[..count * wide],
                &mut r.inject[..count * streams],
                &mut s.row,
                s.row_len,
            )?;
            for inject in r.inject[..count * streams].chunks_exact_mut(streams) {
                hc_down_finish(inject, 0, streams);
            }
        }
        matmul(
            workers,
            ops,
            weights,
            &h.up,
            &r.lo[..count * rank],
            &mut r.gate[..count * wide],
            &mut s.row,
            s.row_len,
        )?;
        for i in 0..count {
            hc_mixed(
                hidden,
                &r.xn[i * wide..(i + 1) * wide],
                &r.gate[i * wide..(i + 1) * wide],
                &mut s.n[i * hidden..(i + 1) * hidden],
            );
        }
        Ok(())
    }

    /// Every stream of every token gains the block's output, in `s.proj`, weighted by the
    /// inject of the mix that fed the block.
    pub(super) fn hyper_combine(&mut self) -> Result<()> {
        let t = self.batch.num_tokens();
        let hidden = self.weights.config().hidden_size as usize;
        let s = &mut *self.s;
        let r = recurrent(&mut s.rec)?;
        let streams = r.streams;
        let wide = streams * hidden;
        for i in 0..t {
            hc_combine(
                &mut s.x[i * wide..(i + 1) * wide],
                &s.proj[i * hidden..(i + 1) * hidden],
                &r.inject[i * streams..(i + 1) * streams],
            );
        }
        Ok(())
    }

    /// The gated delta net; the output projection lands in `s.proj`.
    pub(super) fn delta_net(&mut self, d: &DeltaNetBlock) -> Result<()> {
        let (weights, ops) = (self.weights, self.ops);
        let workers = &mut *self.workers;
        let s = &mut *self.s;
        let r = recurrent(&mut s.rec)?;
        let hidden = weights.config().hidden_size as usize;
        let t = self.batch.num_tokens();
        let shape = r.shape;
        let (channels, value_dim, nv) =
            (shape.conv_channels(), shape.value_dim(), shape.num_v_heads);
        let n = &s.n[..t * hidden];

        // 1. The projections: the convolution's input and `z`, then `beta` and `alpha`.
        for (pair, (a, a_buf), (b, b_buf)) in [
            (&d.qkvz, (channels, &mut r.qkv), (value_dim, &mut r.z)),
            (&d.beta_alpha, (nv, &mut r.beta), (nv, &mut r.alpha)),
        ] {
            match pair {
                Pair::Joined(m) => {
                    let w = a + b;
                    matmul(
                        workers,
                        ops,
                        weights,
                        m,
                        n,
                        &mut r.joined[..t * w],
                        &mut s.row,
                        s.row_len,
                    )?;
                    for (i, row) in r.joined[..t * w].chunks_exact(w).enumerate() {
                        a_buf[i * a..(i + 1) * a].copy_from_slice(&row[..a]);
                        b_buf[i * b..(i + 1) * b].copy_from_slice(&row[a..]);
                    }
                }
                Pair::Split(ma, mb) => {
                    matmul(
                        workers,
                        ops,
                        weights,
                        ma,
                        n,
                        &mut a_buf[..t * a],
                        &mut s.row,
                        s.row_len,
                    )?;
                    matmul(
                        workers,
                        ops,
                        weights,
                        mb,
                        n,
                        &mut b_buf[..t * b],
                        &mut s.row,
                        s.row_len,
                    )?;
                }
            }
        }

        // 2. Token after token, each on its sequence's state.
        let w = DeltaNetWeights {
            conv: &d.conv,
            dt_bias: &d.dt_bias,
            a: &d.a,
            norm: &d.norm,
        };
        let conv_len = shape.conv_state_len();
        for i in 0..t {
            let base =
                r.book.token_slot()[i] as usize * r.slot_len + d.state as usize * r.layer_len;
            let (conv, ssm) = r.state[base..base + r.layer_len].split_at_mut(conv_len);
            delta_net_token(
                &shape,
                ops,
                &w,
                &DeltaNetInput {
                    qkv: &r.qkv[i * channels..(i + 1) * channels],
                    z: &r.z[i * value_dim..(i + 1) * value_dim],
                    beta: &r.beta[i * nv..(i + 1) * nv],
                    alpha: &r.alpha[i * nv..(i + 1) * nv],
                },
                &mut DeltaNetState { conv, ssm },
                (&mut r.conv_out, &mut r.delta),
                &mut r.dn_out[i * value_dim..(i + 1) * value_dim],
            );
        }

        // 3. The output projection.
        matmul(
            workers,
            ops,
            weights,
            &d.out,
            &r.dn_out[..t * value_dim],
            &mut s.proj[..t * hidden],
            &mut s.row,
            s.row_len,
        )
    }

    /// The n-gram embeddings, added to the residual streams.
    pub(super) fn ple(&mut self, p: &PleBlock) -> Result<()> {
        let (weights, ops) = (self.weights, self.ops);
        let workers = &mut *self.workers;
        let s = &mut *self.s;
        let r = recurrent(&mut s.rec)?;
        let cfg = weights.config();
        let hidden = cfg.hidden_size as usize;
        let t = self.batch.num_tokens();
        let wide = r.streams * hidden;
        let Some(sizes) = &r.ple else {
            return Err(super::fault(
                "an n-gram embedding block in a model whose configuration has none".into(),
            ));
        };
        let (heads, hd) = (sizes.heads, sizes.head_dim);
        let conv = PleConv {
            kernel: p.conv.len() / wide,
            dilation: sizes.ngram,
        };
        let history = sizes.history;

        // 1. Gather each token's rows, head after head.
        for i in 0..t {
            for h in 0..heads {
                let row = r.ple_rows[i * heads + h] as usize;
                if row >= p.table.rows {
                    return Err(super::fault(format!(
                        "n-gram row {row} is past the table's {} rows",
                        p.table.rows
                    )));
                }
                let out = &mut r.emb[i * hidden + h * hd..i * hidden + (h + 1) * hd];
                dequantize_row(p.table.dtype, weights.row_bytes(&p.table, row), out)?;
                if p.table_scale != 1.0 {
                    out.iter_mut().for_each(|v| *v *= p.table_scale);
                }
            }
        }
        // 2. Key and value.
        matmul(
            workers,
            ops,
            weights,
            &p.key,
            &r.emb[..t * hidden],
            &mut r.key[..t * wide],
            &mut s.row,
            s.row_len,
        )?;
        matmul(
            workers,
            ops,
            weights,
            &p.value,
            &r.emb[..t * hidden],
            &mut r.value[..t * hidden],
            &mut s.row,
            s.row_len,
        )?;
        // 3. Token after token: the gate, the convolution on its sequence's history, the sum.
        let shape = PleShape {
            streams: r.streams,
            hidden,
            eps: cfg.rms_norm_eps,
        };
        let norms = PleNorms {
            key: &p.norm_key,
            query: &p.norm_query,
            conv: &p.norm_conv,
        };
        let hist_base = r.delta_layers * r.layer_len;
        for i in 0..t {
            let rows = i * wide..(i + 1) * wide;
            ple_gate(
                ops,
                &shape,
                &norms,
                &s.x[rows.clone()],
                &r.value[i * hidden..(i + 1) * hidden],
                &mut PleBufs {
                    key: &mut r.key[rows.clone()],
                    query: &mut r.query,
                    gated: &mut r.gated[rows.clone()],
                    normalized: &mut r.normalized[rows.clone()],
                },
            );
            let base = r.book.token_slot()[i] as usize * r.slot_len + hist_base;
            ple_conv(
                &conv,
                &p.conv,
                &r.normalized[rows.clone()],
                &mut r.state[base..base + history * wide],
                &mut r.ple_conv_out,
            );
            ple_finish(&mut s.x[rows.clone()], &r.gated[rows], &r.ple_conv_out);
        }
        Ok(())
    }
}

/// `sigmoid(gate . x)`: a shared expert's weight for one token.
pub(super) fn shared_gate(ops: &Ops, gate: &[f32], x: &[f32]) -> f32 {
    sigmoid((ops.dot)(gate, x))
}
