//! The CPU backend: the numerical reference for every other backend.
//!
//! It is written to be obviously right before it is fast: one thread, `f32` activations, each
//! step of the forward pass a separate loop over the batch's tokens. With
//! [`SimdLevel::Scalar`] every addition happens in index order; with [`SimdLevel::Neon`] the
//! three inner kernels are vectorised and everything else is the same code.
//!
//! # The forward pass
//!
//! For every layer, over all tokens of the batch:
//!
//! 1. `n = rmsnorm(x)`; `q, k, v = Wq n, Wk n, Wv n` (plus biases for Qwen-2.5).
//! 2. Rotary embedding on every head of `q` and `k`, by the token's position.
//! 3. `k` and `v` are written to the token's place in the KV pool (`slot_mapping`).
//! 4. Each token attends over positions `0..=position` of its own row, reading keys and values
//!    back from the pool through the row's block table. A token therefore sees the stored
//!    (possibly half-precision) form of its own keys and values, exactly as a later decode step
//!    will, which is what makes a chunked prefill and a one-shot prefill agree bit for bit.
//! 5. `x += Wo attention`; `n = rmsnorm(x)`; `x += Wdown (silu(Wgate n) * Wup n)`.
//!
//! Then, for decode rows only: `logits = Wout rmsnorm(x)` and the largest one is the row's token.
//!
//! Step 3 for the whole batch precedes step 4, so a prefill row's later tokens find its earlier
//! ones in the pool.

mod ops;

pub use ops::SimdLevel;

use crate::dequant::dequantize_row;
use crate::f16::{f16_bytes_to_f32, f32_to_f16_bytes};
use crate::kv::{HostKvStore, KvDtype, KvLayout, SharedPool};
use crate::model::{Matrix, ModelWeights, RopePairing};
use crate::rope::rope_table;
use crate::{BackendOptions, BufferHandle, ComputeBackend, FenceId, argmax};
use engine_core::{EngineError, Result};
use engine_proto::{ExecutionBatch, ExecutionResult};
use engine_weights::Dtype;
use ops::Ops;
use std::sync::Arc;
use std::time::Instant;

const NAME: &str = "cpu";

fn fault(reason: String) -> EngineError {
    EngineError::Backend {
        backend: NAME,
        reason,
    }
}

/// Buffers of the forward pass, all sized when the backend is built.
struct Scratch {
    /// The residual stream: one row of `hidden` per token.
    x: Vec<f32>,
    /// Normalised input of the current sub-layer.
    n: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    /// Attention output before the output projection.
    attn: Vec<f32>,
    /// Output of a projection back into the residual stream.
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    /// One decoded weight row.
    row: Vec<f32>,
    /// One head's keys or values of one token, decoded.
    kv_head: Vec<f32>,
    /// One token's keys or values as stored.
    kv_bytes: Vec<u8>,
    /// Attention weights: one row of `max_context` per query head of a key/value head.
    scores: Vec<f32>,
    /// Logits of the last batch's decode rows: one row of `vocab` each.
    logits: Vec<f32>,
}

pub struct CpuBackend {
    weights: Arc<ModelWeights>,
    opts: BackendOptions,
    layout: KvLayout,
    level: SimdLevel,
    ops: Ops,
    rope: Vec<f32>,
    pool: Option<SharedPool>,
    scratch: Scratch,
    /// Rows of the last batch, and how many of the last were decode rows.
    last_rows: usize,
    last_decode: usize,
}

impl CpuBackend {
    /// A backend for `weights` using the fastest kernels this build has.
    pub fn new(weights: Arc<ModelWeights>, opts: BackendOptions) -> Result<CpuBackend> {
        Self::with_simd(weights, opts, SimdLevel::best())
    }

    /// A backend using the kernels of `level`. Asking for a level this build cannot run is an
    /// error, never a quiet step down.
    pub fn with_simd(
        weights: Arc<ModelWeights>,
        opts: BackendOptions,
        level: SimdLevel,
    ) -> Result<CpuBackend> {
        let ops = Ops::for_level(level).ok_or_else(|| {
            EngineError::Unsupported(format!(
                "the {} kernels are not available in this build",
                level.name()
            ))
        })?;
        let cfg = weights.config();
        opts.validate(cfg.max_position_embeddings)?;
        let layout = KvLayout::for_model(cfg, opts.block_tokens, opts.kv_dtype)?;
        let hidden = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let head_dim = cfg.head_dim() as usize;
        let kv_dim = layout.token_elems();
        let group = (cfg.num_attention_heads / cfg.num_kv_heads) as usize;
        let t = opts.max_batch_tokens;
        let scratch = Scratch {
            x: vec![0.0; t * hidden],
            n: vec![0.0; t * hidden],
            q: vec![0.0; t * hidden],
            k: vec![0.0; t * kv_dim],
            v: vec![0.0; t * kv_dim],
            attn: vec![0.0; t * hidden],
            proj: vec![0.0; t * hidden],
            gate: vec![0.0; t * inter],
            up: vec![0.0; t * inter],
            row: vec![0.0; hidden.max(inter)],
            kv_head: vec![0.0; head_dim],
            kv_bytes: vec![0; layout.token_bytes()],
            scores: vec![0.0; group * opts.max_context],
            logits: vec![0.0; opts.max_batch_rows * cfg.vocab_size as usize],
        };
        let rope = rope_table(cfg.rope_theta, head_dim, opts.max_context);
        Ok(CpuBackend {
            weights,
            opts,
            layout,
            level,
            ops,
            rope,
            pool: None,
            scratch,
            last_rows: 0,
            last_decode: 0,
        })
    }

    pub fn simd_level(&self) -> SimdLevel {
        self.level
    }

    pub fn kv_layout(&self) -> &KvLayout {
        &self.layout
    }

    pub fn options(&self) -> &BackendOptions {
        &self.opts
    }

    /// The pool, once [`alloc_kv_pool`](ComputeBackend::alloc_kv_pool) has made it.
    pub fn kv_pool(&self) -> Option<&SharedPool> {
        self.pool.as_ref()
    }

    /// The tier-0 store to give `engine_kv::KvCache`, once the pool exists.
    pub fn kv_store(&self) -> Option<HostKvStore> {
        self.pool.as_ref().map(SharedPool::store)
    }

    fn pool(&self) -> Result<&SharedPool> {
        self.pool
            .as_ref()
            .ok_or_else(|| fault("the KV pool has not been allocated".to_owned()))
    }

    fn check_slot(&self, slot: u32, len: usize) -> Result<&SharedPool> {
        let pool = self.pool()?;
        if slot >= pool.slots() || len > pool.slot_bytes() {
            return Err(EngineError::Protocol(format!(
                "block copy of {len} bytes for slot {slot}: the pool has {} slots of {} bytes",
                pool.slots(),
                pool.slot_bytes()
            )));
        }
        Ok(pool)
    }

    /// Checks everything about a batch that the forward pass indexes with.
    fn check_batch(&self, batch: &ExecutionBatch, pool: &SharedPool) -> Result<()> {
        batch.validate(self.opts.block_tokens)?;
        let bad = |reason: String| Err(EngineError::Protocol(format!("execution batch: {reason}")));
        if batch.num_tokens() > self.opts.max_batch_tokens {
            return bad(format!(
                "{} tokens, the backend was built for {}",
                batch.num_tokens(),
                self.opts.max_batch_tokens
            ));
        }
        if batch.num_rows() > self.opts.max_batch_rows {
            return bad(format!(
                "{} rows, the backend was built for {}",
                batch.num_rows(),
                self.opts.max_batch_rows
            ));
        }
        if let Some(len) = batch
            .context_lens
            .iter()
            .find(|&&len| len as usize > self.opts.max_context)
        {
            return bad(format!(
                "a sequence of {len} tokens, the backend was built for {}",
                self.opts.max_context
            ));
        }
        let vocab = self.weights.config().vocab_size;
        if let Some(id) = batch.token_ids.iter().find(|&&id| id >= vocab) {
            return bad(format!("token id {id}, the vocabulary has {vocab} entries"));
        }
        if let Some(slot) = batch.block_tables.iter().find(|&&s| s >= pool.slots()) {
            return bad(format!(
                "block table names slot {slot}, the pool has {}",
                pool.slots()
            ));
        }
        Ok(())
    }
}

/// `ys[t][r] = row r of m . xs[t]` for every token `t`: `xs` is `tokens` rows of `m.cols`,
/// `ys` is `tokens` rows of `m.rows`. A weight row is decoded once and used for every token.
fn matmul(
    ops: &Ops,
    weights: &ModelWeights,
    m: &Matrix,
    xs: &[f32],
    ys: &mut [f32],
    row_buf: &mut [f32],
) -> Result<()> {
    let tokens = xs.len() / m.cols;
    debug_assert_eq!(xs.len(), tokens * m.cols);
    debug_assert_eq!(ys.len(), tokens * m.rows);
    let bytes = weights.matrix_bytes(m);
    let row_buf = &mut row_buf[..m.cols];
    for (r, row_bytes) in bytes.chunks_exact(m.row_bytes).enumerate() {
        // An f32 row that happens to be aligned in the file is used in place.
        let row: &[f32] = match m.dtype {
            Dtype::F32 => {
                // SAFETY: every bit pattern is a valid `f32`, and `align_to` returns only the
                // correctly aligned middle part of the bytes.
                let (head, mid, _) = unsafe { row_bytes.align_to::<f32>() };
                if head.is_empty() && mid.len() == m.cols {
                    mid
                } else {
                    dequantize_row(m.dtype, row_bytes, row_buf)?;
                    row_buf
                }
            }
            _ => {
                dequantize_row(m.dtype, row_bytes, row_buf)?;
                row_buf
            }
        };
        for t in 0..tokens {
            ys[t * m.rows + r] = (ops.dot)(row, &xs[t * m.cols..(t + 1) * m.cols]);
        }
    }
    Ok(())
}

fn add_bias(ys: &mut [f32], bias: Option<&Vec<f32>>) {
    if let Some(bias) = bias {
        for row in ys.chunks_exact_mut(bias.len()) {
            for (y, b) in row.iter_mut().zip(bias) {
                *y += b;
            }
        }
    }
}

/// Encodes one token's keys or values the way the pool stores them.
fn encode_kv(dtype: KvDtype, src: &[f32], dst: &mut [u8]) {
    match dtype {
        KvDtype::F16 => f32_to_f16_bytes(src, dst),
        KvDtype::F32 => {
            for (x, b) in src.iter().zip(dst.chunks_exact_mut(4)) {
                b.copy_from_slice(&x.to_le_bytes());
            }
        }
    }
}

fn decode_kv(dtype: KvDtype, src: &[u8], dst: &mut [f32]) {
    match dtype {
        KvDtype::F16 => f16_bytes_to_f32(src, dst),
        KvDtype::F32 => {
            for (x, b) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *x = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
    }
}

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &'static str {
        NAME
    }

    fn alloc_kv_pool(&mut self, num_blocks: usize, block_bytes: usize) -> Result<BufferHandle> {
        if self.pool.is_some() {
            return Err(fault("the KV pool is already allocated".to_owned()));
        }
        if block_bytes != self.layout.block_bytes() {
            return Err(EngineError::Config(format!(
                "KV blocks of {block_bytes} bytes were asked for; this model's are {} bytes",
                self.layout.block_bytes()
            )));
        }
        let slots = u32::try_from(num_blocks)
            .map_err(|_| EngineError::Config(format!("{num_blocks} KV blocks is too many")))?;
        self.pool = Some(SharedPool::new(slots, block_bytes)?);
        Ok(BufferHandle(0))
    }

    unsafe fn copy_kv_block_async(
        &self,
        src_ram: *const u8,
        dst_slot: u32,
        len: usize,
    ) -> Result<FenceId> {
        let pool = self.check_slot(dst_slot, len)?;
        // SAFETY: the caller guarantees `src_ram` is readable for `len` bytes; the destination
        // is inside the slot (checked above), and host memory outside the pool cannot overlap it.
        unsafe { std::ptr::copy_nonoverlapping(src_ram, pool.slot_ptr(dst_slot).as_ptr(), len) };
        Ok(FenceId(0))
    }

    unsafe fn read_kv_block_async(
        &self,
        src_slot: u32,
        dst_ram: *mut u8,
        len: usize,
    ) -> Result<FenceId> {
        let pool = self.check_slot(src_slot, len)?;
        // SAFETY: the caller guarantees `dst_ram` is writable for `len` bytes; the source is
        // inside the slot (checked above).
        unsafe { std::ptr::copy_nonoverlapping(pool.slot_ptr(src_slot).as_ptr(), dst_ram, len) };
        Ok(FenceId(0))
    }

    /// Host copies finish before they return, so every fence has signalled.
    fn poll_fence(&self, _fence: FenceId) -> bool {
        true
    }

    fn copy_kv_slot(&mut self, src: u32, dst: u32) -> Result<()> {
        let bytes = self.pool()?.slot_bytes();
        self.check_slot(src, bytes)?;
        let pool = self.check_slot(dst, bytes)?;
        engine_kv::Tier0Store::copy(&mut pool.store(), src, dst)
    }

    fn execute_batch_into(
        &mut self,
        batch: &ExecutionBatch,
        out: &mut ExecutionResult,
    ) -> Result<()> {
        let started = Instant::now();
        out.clear();
        out.batch_id = batch.batch_id;
        self.last_rows = 0;
        self.last_decode = 0;
        let pool = self.pool()?.clone();
        self.check_batch(batch, &pool)?;

        let weights = &*self.weights;
        let cfg = weights.config();
        let ops = &self.ops;
        let layout = &self.layout;
        let s = &mut self.scratch;
        let hidden = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let heads = cfg.num_attention_heads as usize;
        let kv_heads = cfg.num_kv_heads as usize;
        let head_dim = cfg.head_dim() as usize;
        let kv_dim = layout.token_elems();
        let group = heads / kv_heads;
        let b = layout.block_tokens as usize;
        let elem = layout.dtype.bytes();
        let half_split = weights.rope_pairing() == RopePairing::HalfSplit;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let t = batch.num_tokens();
        let max_ctx = self.opts.max_context;

        // Embeddings.
        let embed = weights.embed();
        for (i, &id) in batch.token_ids.iter().enumerate() {
            dequantize_row(
                embed.dtype,
                weights.row_bytes(embed, id as usize),
                &mut s.x[i * hidden..(i + 1) * hidden],
            )?;
        }

        for (l, lw) in weights.layers().iter().enumerate() {
            // 1. Normalise; project to queries, keys and values.
            for i in 0..t {
                let r = i * hidden..(i + 1) * hidden;
                ops::rms_norm(
                    ops,
                    &s.x[r.clone()],
                    &lw.attn_norm,
                    cfg.rms_norm_eps,
                    &mut s.n[r],
                );
            }
            let n = &s.n[..t * hidden];
            matmul(ops, weights, &lw.q, n, &mut s.q[..t * hidden], &mut s.row)?;
            matmul(ops, weights, &lw.k, n, &mut s.k[..t * kv_dim], &mut s.row)?;
            matmul(ops, weights, &lw.v, n, &mut s.v[..t * kv_dim], &mut s.row)?;
            add_bias(&mut s.q[..t * hidden], lw.q_bias.as_ref());
            add_bias(&mut s.k[..t * kv_dim], lw.k_bias.as_ref());
            add_bias(&mut s.v[..t * kv_dim], lw.v_bias.as_ref());

            // 2. Rotary embedding, then 3. store keys and values.
            for i in 0..t {
                let pos = batch.positions[i] as usize;
                let cs = &self.rope[pos * head_dim..(pos + 1) * head_dim];
                for head in s.q[i * hidden..(i + 1) * hidden].chunks_exact_mut(head_dim) {
                    ops::rope(head, cs, half_split);
                }
                for head in s.k[i * kv_dim..(i + 1) * kv_dim].chunks_exact_mut(head_dim) {
                    ops::rope(head, cs, half_split);
                }
                let target = batch.slot_mapping[i] as usize;
                let (slot, tok) = ((target / b) as u32, target % b);
                encode_kv(
                    layout.dtype,
                    &s.k[i * kv_dim..(i + 1) * kv_dim],
                    &mut s.kv_bytes,
                );
                pool.write(slot, layout.key_offset(l, tok), &s.kv_bytes);
                encode_kv(
                    layout.dtype,
                    &s.v[i * kv_dim..(i + 1) * kv_dim],
                    &mut s.kv_bytes,
                );
                pool.write(slot, layout.value_offset(l, tok), &s.kv_bytes);
            }

            // 4. Attention over the pool.
            let head_bytes = head_dim * elem;
            for row in batch.rows() {
                for i in row.tokens.clone() {
                    let ctx = batch.positions[i] as usize + 1;
                    let out_row = &mut s.attn[i * hidden..(i + 1) * hidden];
                    out_row.fill(0.0);
                    for g in 0..kv_heads {
                        for j in 0..ctx {
                            let slot = row.block_table[j / b];
                            let off = layout.key_offset(l, j % b) + g * head_bytes;
                            pool.read(slot, off, &mut s.kv_bytes[..head_bytes]);
                            decode_kv(layout.dtype, &s.kv_bytes[..head_bytes], &mut s.kv_head);
                            for hh in 0..group {
                                let h = g * group + hh;
                                let q = &s.q[i * hidden + h * head_dim..][..head_dim];
                                s.scores[hh * max_ctx + j] = (ops.dot)(q, &s.kv_head) * scale;
                            }
                        }
                        for hh in 0..group {
                            ops::softmax(&mut s.scores[hh * max_ctx..hh * max_ctx + ctx]);
                        }
                        for j in 0..ctx {
                            let slot = row.block_table[j / b];
                            let off = layout.value_offset(l, j % b) + g * head_bytes;
                            pool.read(slot, off, &mut s.kv_bytes[..head_bytes]);
                            decode_kv(layout.dtype, &s.kv_bytes[..head_bytes], &mut s.kv_head);
                            for hh in 0..group {
                                let h = g * group + hh;
                                (ops.axpy)(
                                    s.scores[hh * max_ctx + j],
                                    &s.kv_head,
                                    &mut out_row[h * head_dim..(h + 1) * head_dim],
                                );
                            }
                        }
                    }
                }
            }

            // 5. Output projection and residual; feed-forward and residual.
            let proj = &mut s.proj[..t * hidden];
            matmul(ops, weights, &lw.o, &s.attn[..t * hidden], proj, &mut s.row)?;
            add_bias(proj, lw.o_bias.as_ref());
            for (x, p) in s.x[..t * hidden].iter_mut().zip(proj.iter()) {
                *x += p;
            }
            for i in 0..t {
                let r = i * hidden..(i + 1) * hidden;
                ops::rms_norm(
                    ops,
                    &s.x[r.clone()],
                    &lw.ffn_norm,
                    cfg.rms_norm_eps,
                    &mut s.n[r],
                );
            }
            let n = &s.n[..t * hidden];
            matmul(
                ops,
                weights,
                &lw.gate,
                n,
                &mut s.gate[..t * inter],
                &mut s.row,
            )?;
            matmul(ops, weights, &lw.up, n, &mut s.up[..t * inter], &mut s.row)?;
            ops::swiglu(&mut s.gate[..t * inter], &s.up[..t * inter]);
            let proj = &mut s.proj[..t * hidden];
            matmul(
                ops,
                weights,
                &lw.down,
                &s.gate[..t * inter],
                proj,
                &mut s.row,
            )?;
            for (x, p) in s.x[..t * hidden].iter_mut().zip(proj.iter()) {
                *x += p;
            }
        }

        // Logits and the chosen token, for decode rows. Their tokens are the batch's last ones,
        // one per row.
        let decode = batch.num_decode_seqs as usize;
        let rows = batch.num_rows();
        let vocab = cfg.vocab_size as usize;
        let first_token = t - decode;
        for d in 0..decode {
            let i = first_token + d;
            ops::rms_norm(
                ops,
                &s.x[i * hidden..(i + 1) * hidden],
                weights.final_norm(),
                cfg.rms_norm_eps,
                &mut s.n[d * hidden..(d + 1) * hidden],
            );
        }
        matmul(
            ops,
            weights,
            weights.output(),
            &s.n[..decode * hidden],
            &mut s.logits[..decode * vocab],
            &mut s.row,
        )?;
        self.last_rows = rows;
        self.last_decode = decode;
        for d in 0..decode {
            let token = argmax(NAME, &s.logits[d * vocab..(d + 1) * vocab])?;
            out.sampled_tokens.push(((rows - decode + d) as u64, token));
        }
        out.telemetry_us = started.elapsed().as_micros() as u64;
        Ok(())
    }

    fn logits(&self, row: usize) -> Option<&[f32]> {
        let first_decode = self.last_rows - self.last_decode;
        if row < first_decode || row >= self.last_rows {
            return None;
        }
        let vocab = self.weights.config().vocab_size as usize;
        let d = row - first_decode;
        Some(&self.scratch.logits[d * vocab..(d + 1) * vocab])
    }
}
