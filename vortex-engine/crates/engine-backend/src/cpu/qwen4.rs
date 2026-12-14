//! Qwen4 on the CPU: each sequence's recurrent state, kept in slots the batch names
//! (`ExecutionBatch::state_slots`), and the passes of Qwen4's blocks over a batch (the
//! hyper-connection mixes, the gated delta net, the n-gram embeddings). The arithmetic of one
//! token is in `delta_net.rs`, `hyper.rs` and `ple.rs`.
//!
//! # State slots
//!
//! A slot holds one sequence's state: for every delta-net layer its convolution tail and its
//! `num_v_heads` states, the n-gram embeddings' convolution tail, and the last `ngram - 1`
//! tokens (the n-gram hash's predecessors). All of it is allocated when the backend is built.
//!
//! A row of a batch names its slot. A row at position 0 starts the slot afresh; any other row
//! must continue the slot exactly where it stopped (the position after the last token it
//! computed), because the state cannot be wound back: a speculative draft's rejected tokens
//! cannot be undone, and a sequence cannot be recomputed from the middle. Anything else is
//! refused before the batch changes anything. Within one batch a slot's rows follow each other
//! in position order, and only its first row may start it afresh.
//!
//! If a batch fails part-way, the slots it touched are marked as having no state, so a later
//! row that tries to continue one is refused rather than computed on a half-updated state.
//!
//! The tokens of a batch are taken one after another for the recurrent steps (the
//! convolutions and the delta rule), in batch order, which is each sequence's position order;
//! the matrix products are shared out between the threads as for every model.

use super::delta_net::{
    DeltaNetInput, DeltaNetShape, DeltaNetState, DeltaNetWeights, delta_net_token,
};
use super::hyper::{hc_combine, hc_down_finish, hc_expand, hc_mixed, hc_norm};
use super::ops::{Ops, sigmoid};
use super::ple::{
    PleBufs, PleConv, PleHash, PleNorms, PleShape, ple_conv, ple_finish, ple_gate, ple_rows,
};
use super::{Pass, matmul};
use crate::BackendOptions;
use crate::dequant::dequantize_row;
use crate::model::{DeltaNetBlock, HyperMix, Inject, ModelWeights, Pair, PleBlock};
use engine_core::qwen4::Qwen4Config;
use engine_core::{EngineError, Qwen4Mixer, Result};
use engine_proto::ExecutionBatch;

/// A slot with no state to continue.
const NO_STATE: u32 = u32::MAX;
/// A predecessor the window does not have.
const MISSING: u32 = u32::MAX;
/// llama.cpp's `LLAMA_MAX_PLE_NGRAM`.
const MAX_NGRAM: usize = 8;

fn protocol(reason: String) -> EngineError {
    EngineError::Protocol(format!("execution batch: {reason}"))
}

/// The n-gram embeddings' sizes and hash settings.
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
    /// The position each slot continues at, or [`NO_STATE`].
    next_pos: Vec<u32>,
    /// The batch's view of `next_pos` while it is checked; it becomes `next_pos` when the batch
    /// succeeds.
    pending: Vec<u32>,
    /// The number of the last batch that used each slot.
    stamp: Vec<u64>,
    batches: u64,
    /// The last `ngram - 1` tokens of each slot, oldest first ([`MISSING`] where there is none).
    window: Vec<u32>,
    /// Each token's slot.
    token_slot: Vec<u32>,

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
    /// recurrent state. A Qwen4 model needs at least one state slot and, if its attention is
    /// indexed, a context no longer than the indexer's budget.
    pub(super) fn for_model(
        weights: &ModelWeights,
        opts: &BackendOptions,
    ) -> Result<Option<Recurrent>> {
        let Some(q) = &weights.config().qwen4 else {
            if opts.state_slots != 0 {
                return Err(EngineError::Config(format!(
                    "{} state slots were asked for, but this model keeps no recurrent state",
                    opts.state_slots
                )));
            }
            return Ok(None);
        };
        if opts.state_slots == 0 {
            return Err(EngineError::Config(
                "this model keeps a recurrent state per sequence (Qwen4's delta-net layers): \
                 BackendOptions::state_slots must be at least 1"
                    .to_owned(),
            ));
        }
        Self::check_context(q, opts.max_context)?;
        Ok(Some(Self::new(q, opts)))
    }

    /// Sparse attention (the indexer choosing cells) is not implemented: with a context no
    /// longer than its budget it chooses every cell, which is the dense attention computed here.
    fn check_context(q: &Qwen4Config, max_context: usize) -> Result<()> {
        let indexed = q.layers[..q.num_layers as usize]
            .iter()
            .any(|l| matches!(l, Qwen4Mixer::Attention { compress_ratio } if *compress_ratio > 0));
        if indexed && max_context > q.indexer.top_k as usize {
            return Err(EngineError::Unsupported(format!(
                "a context of {max_context} tokens: this model's attention indexer chooses {} \
                 cells, and beyond that budget its sparse attention is not implemented \
                 (docs/MODEL_SUPPORT_PLAN.md, stage 6); build the backend with max_context at \
                 most {}",
                q.indexer.top_k, q.indexer.top_k
            )));
        }
        Ok(())
    }

    fn new(q: &Qwen4Config, opts: &BackendOptions) -> Recurrent {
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
        let n_prev = ple.as_ref().map_or(0, |p| p.ngram - 1);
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
            next_pos: vec![NO_STATE; slots],
            pending: vec![NO_STATE; slots],
            stamp: vec![0; slots],
            batches: 0,
            window: vec![MISSING; slots * n_prev],
            token_slot: vec![0; t],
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

    /// Checks the batch's state slots against the rules in the module documentation, changing
    /// nothing.
    pub(super) fn check(&mut self, batch: &ExecutionBatch) -> Result<()> {
        let rows = batch.num_rows();
        if batch.state_slots.len() != rows {
            return Err(protocol(format!(
                "this model keeps a recurrent state per sequence, so every row needs a state \
                 slot; {rows} rows have {}",
                batch.state_slots.len()
            )));
        }
        self.batches += 1;
        let stamp = self.batches;
        self.pending.copy_from_slice(&self.next_pos);
        for (r, (row, &slot)) in batch.rows().zip(&batch.state_slots).enumerate() {
            let s = slot as usize;
            let first = batch.positions[row.tokens.start];
            let seen = self.stamp[s] == stamp;
            if first == 0 && seen {
                return Err(protocol(format!(
                    "row {r} starts state slot {slot} afresh, but an earlier row of the batch \
                     uses it"
                )));
            }
            if first != 0 && self.pending[s] != first {
                let at = match self.pending[s] {
                    NO_STATE => "has no state to continue (it was never started, or a failed \
                                 batch left it unusable); start it at position 0"
                        .to_owned(),
                    p => format!("continues at position {p}"),
                };
                return Err(protocol(format!(
                    "row {r} continues state slot {slot} at position {first}, but the slot {at} \
                     (a recurrent state cannot be wound back)"
                )));
            }
            self.stamp[s] = stamp;
            self.pending[s] = row.context_len;
        }
        Ok(())
    }

    /// Starts the batch [`check`](Self::check) accepted: slots whose first row is at position 0
    /// are cleared, each token's slot is noted, and the n-gram embeddings' rows are hashed (the
    /// token windows move on).
    pub(super) fn start(&mut self, batch: &ExecutionBatch) {
        let n_prev = self.ple.as_ref().map_or(0, |p| p.ngram - 1);
        for (row, &slot) in batch.rows().zip(&batch.state_slots) {
            let s = slot as usize;
            if batch.positions[row.tokens.start] == 0 {
                self.state[s * self.slot_len..(s + 1) * self.slot_len].fill(0.0);
                self.window[s * n_prev..(s + 1) * n_prev].fill(MISSING);
            }
            self.token_slot[row.tokens.clone()].fill(slot);
        }
    }

    /// Hashes every token's n-gram embedding rows (`q` is the model's configuration).
    pub(super) fn hash_ple(&mut self, q: &Qwen4Config, batch: &ExecutionBatch) {
        let (Some(sizes), Some(p)) = (&self.ple, &q.ple) else {
            return;
        };
        let n_prev = sizes.ngram - 1;
        let heads = sizes.heads;
        let hash = PleHash {
            ngram: sizes.ngram,
            heads_per_ngram: p.heads_per_ngram as usize,
            eos: p.eos_token_id,
            multipliers: &p.layer_multipliers,
            offsets: &p.head_offsets,
            vocab_sizes: &p.head_vocab_sizes,
        };
        let mut prev = [None; MAX_NGRAM];
        for (row, &slot) in batch.rows().zip(&batch.state_slots) {
            let window = &mut self.window[slot as usize * n_prev..(slot as usize + 1) * n_prev];
            for i in row.tokens {
                let token = batch.token_ids[i];
                for (p, &w) in prev.iter_mut().zip(window.iter()) {
                    *p = (w != MISSING).then_some(w);
                }
                ple_rows(
                    &hash,
                    token,
                    &prev[..n_prev],
                    &mut self.ple_rows[i * heads..(i + 1) * heads],
                );
                if n_prev > 0 {
                    window.copy_within(1.., 0);
                    window[n_prev - 1] = token;
                }
            }
        }
    }

    /// The batch succeeded: its slots continue after its rows.
    pub(super) fn finish(&mut self) {
        self.next_pos.copy_from_slice(&self.pending);
    }

    /// The batch failed part-way: its slots have no state to continue.
    pub(super) fn abandon(&mut self, batch: &ExecutionBatch) {
        for &slot in &batch.state_slots {
            self.next_pos[slot as usize] = NO_STATE;
        }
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
            let base = r.token_slot[i] as usize * r.slot_len + d.state as usize * r.layer_len;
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
            let base = r.token_slot[i] as usize * r.slot_len + hist_base;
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
