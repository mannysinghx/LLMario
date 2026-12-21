//! The CPU backend: the numerical reference for every other backend.
//!
//! It is written to be obviously right before it is fast: `f32` activations, each step of the
//! forward pass a separate loop over the batch's tokens. With [`SimdLevel::Scalar`] every
//! addition happens in index order; with [`SimdLevel::Neon`] the three inner kernels are
//! vectorised and everything else is the same code.
//!
//! # Threads
//!
//! The three steps that take the time are shared out between the backend's threads
//! ([`CpuBackend::with_threads`]): the rows of a matrix product, the attention of one head of
//! keys of one token, and the activation of one token. Each of those outputs is computed by
//! the same code, in the same order, whichever thread does it, and no output is a sum over
//! what several threads did. So the logits are the same bits for every number of threads,
//! and one thread ([`CpuBackend::with_simd`]) is this backend exactly as it was before it had
//! any. Nothing is allocated and no lock is taken to share the work out (`workers.rs`).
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
//!
//! That is the `dense` recipe. Other recipes swap blocks (see `model.rs`): head norms and wider
//! query heads, experts (with a shared expert), and for Qwen4 hyper-connected streams around
//! every block, gated attention with partial rotation, gated delta nets and n-gram embeddings.
//! Qwen4's recurrent blocks run token after token on each row's state slot (`qwen4.rs` says
//! what a batch must do with its slots); its attention is batched like any other.

// Qwen4's blocks, one token at a time (stage 3 part B of docs/MODEL_SUPPORT_PLAN.md), and
// their passes over a batch with each sequence's state (stage 4, `qwen4.rs`).
mod delta_net;
mod gated_attention;
mod hyper;
mod kimi;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod kimi_dot;
mod ops;
pub(crate) mod ple;
mod qwen4;
mod sparse;
mod workers;

pub use ops::SimdLevel;
pub use workers::{MAX_THREADS, default_threads};

use crate::advice::{Advisor, RowAdviceStats, Table};
use crate::batch::{check_batch, check_slot};
use crate::dequant::dequantize_row;
use crate::f16::{f16_bytes_to_f32, f32_to_f16_bytes};
use crate::kv::{HostKvStore, KvDtype, KvLayout, SharedPool};
use crate::model::{
    AttentionBlock, Connect, FeedForward, Head, Matrix, Mixer, ModelWeights, MoeBlock, Residual,
    RopePairing, SwiGluBlock,
};
use crate::rope::{imrope_text_table, rope_table};
use crate::{BackendOptions, BufferHandle, ComputeBackend, FenceId, argmax};
use engine_core::{EngineError, Result};
use engine_proto::{ExecutionBatch, ExecutionResult};
use engine_weights::Dtype;
use gated_attention::{apply_output_gate, rotate_partial, split_query_gate};
use ops::Ops;
use qwen4::Recurrent;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;
use workers::{Parted, Workers};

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
    /// One decoded weight row for every thread: `row_len` floats each.
    row: Vec<f32>,
    row_len: usize,
    /// One head's keys or values of one token, decoded, for every thread.
    kv_head: Vec<f32>,
    /// One head's keys or values of one token as stored, for every thread.
    kv_head_bytes: Vec<u8>,
    /// One token's keys or values as stored.
    kv_bytes: Vec<u8>,
    /// Attention weights for every thread: one row of `att_cap` per query head of a key/value
    /// head.
    scores: Vec<f32>,
    /// Most positions one token attends to: `max_context`, or less when every attention layer
    /// is indexed.
    att_cap: usize,
    /// The sparse-attention indexer's buffers; `None` for a model without one, or when
    /// attention is dense by request ([`CpuBackend::with_dense_attention`]).
    index: Option<IndexScratch>,
    /// Where each token's row has its block table in the batch: first and one past the last.
    tables: Vec<(u32, u32)>,
    /// Logits of the last batch's decode rows: one row of `vocab` each.
    logits: Vec<f32>,
    /// Mixture-of-experts buffers; empty for a model without experts.
    moe: MoeScratch,
    /// Qwen4's recurrent state and buffers; `None` for every other model.
    rec: Option<Recurrent>,
    kimi: Option<kimi::State>,
}

/// What the sparse-attention indexer needs (`sparse.rs`), sized for the largest batch: `t`
/// tokens of `heads` query heads of `dim`, keys pooled by `pool`.
struct IndexScratch {
    /// Each token's queries (`heads * dim`) and raw key (`dim`).
    q: Vec<f32>,
    k: Vec<f32>,
    /// One key as stored, a group's raw keys decoded (`pool * dim`), and two keys of `dim`.
    bytes: Vec<u8>,
    raws: Vec<f32>,
    sum: Vec<f32>,
    key: Vec<f32>,
    /// For every thread: one key decoded and as stored, and the scores and order of up to
    /// `max_groups` groups.
    thread_key: Vec<f32>,
    thread_bytes: Vec<u8>,
    scores: Vec<f32>,
    order: Vec<u32>,
    max_groups: usize,
    /// Each token's chosen positions (`cap` each) and how many.
    cells: Vec<u32>,
    lens: Vec<usize>,
    cap: usize,
    /// Selections that scored groups, and those decided by a tie (see `sparse::choose`).
    selections: AtomicU64,
    ties: AtomicU64,
}

impl IndexScratch {
    /// Buffers for `weights`' indexers, or `None` if it has none. All indexers of a model share
    /// one shape.
    fn for_model(
        weights: &ModelWeights,
        opts: &BackendOptions,
        layout: &KvLayout,
        threads: usize,
    ) -> Option<IndexScratch> {
        let x = weights.layers().iter().find_map(|l| match &l.mixer {
            Mixer::Attention(a) => a.indexer.as_ref(),
            _ => None,
        })?;
        let (t, dim, elem) = (opts.max_batch_tokens, x.head_dim, layout.dtype.bytes());
        let max_groups = opts.max_context / x.pool;
        let cap = opts.max_context.min(x.top_k + x.pool - 1);
        Some(IndexScratch {
            q: vec![0.0; t * x.heads * dim],
            k: vec![0.0; t * dim],
            bytes: vec![0; dim * elem],
            raws: vec![0.0; x.pool * dim],
            sum: vec![0.0; dim],
            key: vec![0.0; dim],
            thread_key: vec![0.0; threads * dim],
            thread_bytes: vec![0; threads * dim * elem],
            scores: vec![0.0; threads * max_groups],
            order: vec![0; threads * max_groups],
            max_groups,
            cells: vec![0; t * cap],
            lens: vec![0; t],
            cap,
            selections: AtomicU64::new(0),
            ties: AtomicU64::new(0),
        })
    }
}

/// What a mixture of experts needs besides the feed-forward buffers, sized for the largest
/// batch: `t` tokens, `e` experts, `k` chosen per token.
#[derive(Default)]
struct MoeScratch {
    /// The router's output, then its softmax: `e` per token.
    probs: Vec<f32>,
    /// Each token's chosen experts and their weights: `k` per token.
    picks: Vec<u32>,
    pick_weights: Vec<f32>,
    /// Where each expert's tokens start in `order` (`e + 1` entries), and a cursor each.
    starts: Vec<usize>,
    cursor: Vec<usize>,
    /// The tokens grouped by expert, and the weight of each: `t * k`.
    order: Vec<u32>,
    order_weights: Vec<f32>,
    /// One expert's tokens' inputs, gathered, and its outputs: `t` rows of `hidden`.
    input: Vec<f32>,
    output: Vec<f32>,
}

pub struct CpuBackend {
    weights: Arc<ModelWeights>,
    opts: BackendOptions,
    layout: KvLayout,
    level: SimdLevel,
    ops: Ops,
    workers: Workers,
    rope: Vec<f32>,
    pool: Option<SharedPool>,
    scratch: Scratch,
    /// Hints each batch's embedding and n-gram rows to the OS before they are read.
    advice: Advisor,
    /// Rows of the last batch, and how many of the last were decode rows.
    last_rows: usize,
    last_decode: usize,
}

impl CpuBackend {
    /// A backend for `weights` using the fastest kernels this build has, on
    /// [`default_threads`] threads.
    pub fn new(weights: Arc<ModelWeights>, opts: BackendOptions) -> Result<CpuBackend> {
        Self::with_threads(weights, opts, SimdLevel::best(), default_threads())
    }

    /// A backend using the kernels of `level` on one thread. Asking for a level this build
    /// cannot run is an error, never a quiet step down.
    pub fn with_simd(
        weights: Arc<ModelWeights>,
        opts: BackendOptions,
        level: SimdLevel,
    ) -> Result<CpuBackend> {
        Self::with_threads(weights, opts, level, 1)
    }

    /// A backend using the kernels of `level` on `threads` threads: the calling thread of
    /// each batch and `threads - 1` more, which exist until the backend is dropped. The
    /// results do not depend on `threads`. No thread, or more than [`MAX_THREADS`], is an
    /// error.
    pub fn with_threads(
        weights: Arc<ModelWeights>,
        opts: BackendOptions,
        level: SimdLevel,
        threads: usize,
    ) -> Result<CpuBackend> {
        Self::build(weights, opts, level, threads, false)
    }

    /// For checks only: as [`CpuBackend::with_threads`], but every attention layer attends to
    /// all earlier positions and a sparse-attention indexer (Qwen4) is not run. Past the
    /// indexer's budget that is not the model as trained; it shows how much a difference owes
    /// to the positions chosen. Up to the budget the results are the same to the bit.
    pub fn with_dense_attention(
        weights: Arc<ModelWeights>,
        opts: BackendOptions,
        level: SimdLevel,
        threads: usize,
    ) -> Result<CpuBackend> {
        tracing::warn!("dense attention by request: the sparse-attention indexer is not run");
        Self::build(weights, opts, level, threads, true)
    }

    fn build(
        weights: Arc<ModelWeights>,
        opts: BackendOptions,
        level: SimdLevel,
        threads: usize,
        dense: bool,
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
        let head_dim = cfg.head_dim() as usize;
        let q_dim = cfg.q_dim() as usize;
        // The widest feed-forward hidden layer: the dense one or an expert.
        let inter = cfg.moe.as_ref().map_or(cfg.intermediate_size, |m| {
            m.expert_intermediate_size.max(cfg.intermediate_size)
        }) as usize;
        let kv_dim = layout.token_elems();
        let group = (cfg.num_attention_heads / cfg.num_kv_heads) as usize;
        let t = opts.max_batch_tokens;
        let workers = Workers::new(threads)?;
        let (rec, kimi) = if cfg.arch == engine_core::ModelArch::KimiLinear {
            (None, Some(kimi::State::new(&weights, &opts)?))
        } else {
            (Recurrent::for_model(&weights, &opts)?, None)
        };
        // Residual streams per token: several for hyper-connections.
        let streams = rec.as_ref().map_or(1, Recurrent::streams);
        // The longest row of any matrix: what one row of weights decodes to.
        let row_len = weights
            .matrices()
            .map(|m| m.cols)
            .fold(hidden.max(inter).max(q_dim), usize::max);
        let moe = match &cfg.moe {
            None => MoeScratch::default(),
            Some(m) => {
                let (e, k) = (m.num_experts as usize, m.experts_per_token as usize);
                MoeScratch {
                    probs: vec![0.0; t * e],
                    picks: vec![0; t * k],
                    pick_weights: vec![0.0; t * k],
                    starts: vec![0; e + 1],
                    cursor: vec![0; e],
                    order: vec![0; t * k],
                    order_weights: vec![0.0; t * k],
                    input: vec![0.0; t * hidden],
                    output: vec![0.0; t * hidden],
                }
            }
        };
        let index = if dense {
            None
        } else {
            IndexScratch::for_model(&weights, &opts, &layout, threads)
        };
        // Positions one token attends to: all of its context, unless every attention layer
        // chooses at most `cap` of them.
        let every_attention_indexed = weights.layers().iter().all(|l| match &l.mixer {
            Mixer::Attention(a) => a.indexer.is_some(),
            _ => true,
        });
        let att_cap = match &index {
            Some(ix) if every_attention_indexed => ix.cap,
            _ => opts.max_context,
        };
        let scratch = Scratch {
            x: vec![0.0; t * hidden * streams],
            n: vec![0.0; t * hidden],
            q: vec![0.0; t * q_dim],
            k: vec![0.0; t * kv_dim],
            v: vec![0.0; t * kv_dim],
            attn: vec![0.0; t * q_dim],
            proj: vec![0.0; t * hidden],
            gate: vec![0.0; t * inter],
            up: vec![0.0; t * inter],
            row: vec![0.0; threads * row_len],
            row_len,
            kv_head: vec![0.0; threads * head_dim],
            kv_head_bytes: vec![0; threads * head_dim * layout.dtype.bytes()],
            kv_bytes: vec![0; layout.token_bytes()],
            scores: vec![0.0; threads * group * att_cap],
            att_cap,
            index,
            tables: vec![(0, 0); t],
            logits: vec![0.0; opts.max_batch_rows * cfg.vocab_size as usize],
            moe,
            rec,
            kimi,
        };
        // A table of `rope_dims` per position: the head dimension, except for Qwen4, which
        // turns part of each head with IMRoPE (a plain rotation for text).
        let rope = match &cfg.qwen4 {
            Some(q) => imrope_text_table(
                q.attention.rope_theta,
                q.attention.rope_dims as usize,
                q.attention.rope_sections,
                opts.max_context,
            )?,
            None => rope_table(cfg.rope_theta, head_dim, opts.max_context),
        };
        Ok(CpuBackend {
            weights,
            opts,
            layout,
            level,
            ops,
            workers,
            rope,
            pool: None,
            scratch,
            advice: Advisor::new(),
            last_rows: 0,
            last_decode: 0,
        })
    }

    pub fn simd_level(&self) -> SimdLevel {
        self.level
    }

    /// Whether each batch's embedding and n-gram rows are hinted to the OS before they are
    /// read (on by default). Off, they are read one after another, which gives the same bits:
    /// for timing a build with itself.
    #[doc(hidden)]
    pub fn set_row_advice(&mut self, on: bool) {
        self.advice.set(on);
    }

    /// Rows hinted since the backend was built, and the hints refused.
    pub fn row_advice(&self) -> RowAdviceStats {
        self.advice.stats()
    }

    /// The number of threads a batch is computed on.
    pub fn threads(&self) -> usize {
        self.workers.threads()
    }

    pub fn kv_layout(&self) -> &KvLayout {
        &self.layout
    }

    /// Sparse-attention choices made since the backend was built that had more groups to
    /// choose from than the budget (every token and indexed layer counts), and how many of
    /// them a tie of scores decided (`sparse::choose`): `(choices, ties)`. `(0, 0)` for a model
    /// without an indexer.
    pub fn sparse_choices(&self) -> (u64, u64) {
        self.scratch.index.as_ref().map_or((0, 0), |ix| {
            (
                ix.selections.load(Ordering::Relaxed),
                ix.ties.load(Ordering::Relaxed),
            )
        })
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
        check_slot(slot, len, pool.slots(), pool.slot_bytes())?;
        Ok(pool)
    }
}

/// The fewest rows of a matrix product worth handing to a thread as one part.
const PART_ROWS: usize = 16;
/// Parts for every thread, so that a thread that starts late or runs slowly leaves most of
/// its share of the rows to the others. (The call still waits for that thread to have
/// looked: see [`Workers::run`].)
const PARTS_PER_THREAD: usize = 4;

/// `ys[t][r] = row r of m . xs[t]` for every token `t`: `xs` is `tokens` rows of `m.cols`,
/// `ys` is `tokens` rows of `m.rows`. A weight row is decoded once and used for every token.
/// The rows are shared out between the threads; `row_bufs` is `row_len` floats for each.
#[allow(clippy::too_many_arguments)]
fn matmul(
    workers: &mut Workers,
    ops: &Ops,
    weights: &ModelWeights,
    m: &Matrix,
    xs: &[f32],
    ys: &mut [f32],
    row_bufs: &mut [f32],
    row_len: usize,
) -> Result<()> {
    let tokens = xs.len() / m.cols;
    debug_assert_eq!(xs.len(), tokens * m.cols);
    debug_assert_eq!(ys.len(), tokens * m.rows);
    let bytes = weights.matrix_bytes(m);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if weights.config().arch == engine_core::ModelArch::KimiLinear
        && ops.packed_dot
        && kimi_dot::product(workers, m, bytes, xs, ys)
    {
        return Ok(());
    }
    let rows = bytes.len() / m.row_bytes;
    assert!(rows <= m.rows && m.cols <= row_len);
    let per_part = rows
        .div_ceil(workers.threads() * PARTS_PER_THREAD)
        .max(PART_ROWS);
    let ys = Parted::new(ys);
    let row_bufs = Parted::new(row_bufs);
    let failed = OnceLock::new();
    workers.run(rows.div_ceil(per_part), &|thread, part| {
        // SAFETY: no two parts running at once have the same thread number, and each thread's
        // buffer is its own `row_len` floats.
        let row_buf = unsafe { row_bufs.slice(thread * row_len, m.cols) };
        for r in part * per_part..rows.min((part + 1) * per_part) {
            let row_bytes = &bytes[r * m.row_bytes..(r + 1) * m.row_bytes];
            // An f32 row that happens to be aligned in the file is used in place.
            let aligned: Option<&[f32]> = match m.dtype {
                Dtype::F32 => {
                    // SAFETY: every bit pattern is a valid `f32`, and `align_to` returns only
                    // the correctly aligned middle part of the bytes.
                    let (head, mid, _) = unsafe { row_bytes.align_to::<f32>() };
                    (head.is_empty() && mid.len() == m.cols).then_some(mid)
                }
                _ => None,
            };
            let row: &[f32] = match aligned {
                Some(row) => row,
                None => {
                    if let Err(e) = dequantize_row(m.dtype, row_bytes, row_buf) {
                        // The first error is the one reported.
                        let _ = failed.set(e);
                        return;
                    }
                    row_buf
                }
            };
            for t in 0..tokens {
                let y = (ops.dot)(row, &xs[t * m.cols..(t + 1) * m.cols]);
                // SAFETY: row `r` belongs to this part alone, so does element `r` of every
                // token's output.
                unsafe { ys.set(t * m.rows + r, y) };
            }
        }
    });
    match failed.into_inner() {
        Some(e) => Err(e),
        None => Ok(()),
    }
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

/// One forward pass's view of the backend: what every block reads, and the scratch it writes.
/// The hidden state is `s.x`; a block reads it, and leaves its output in `s.proj` for the
/// residual to add.
struct Pass<'a> {
    weights: &'a ModelWeights,
    ops: &'a Ops,
    layout: &'a KvLayout,
    workers: &'a mut Workers,
    s: &'a mut Scratch,
    pool: &'a SharedPool,
    batch: &'a ExecutionBatch,
    rope: &'a [f32],
}

impl Pass<'_> {
    /// The input of the next block, in `s.n`, from the residual stream.
    fn connect_in(&mut self, connect: &Connect) -> Result<()> {
        let t = self.batch.num_tokens();
        let cfg = self.weights.config();
        let hidden = cfg.hidden_size as usize;
        let (ops, s) = (self.ops, &mut *self.s);
        match connect {
            Connect::Norm(w) => {
                for i in 0..t {
                    let r = i * hidden..(i + 1) * hidden;
                    ops::rms_norm(ops, &s.x[r.clone()], w, cfg.rms_norm_eps, &mut s.n[r]);
                }
            }
            Connect::Hyper(h) => self.hyper_mix(h, 0, t)?,
        }
        Ok(())
    }

    /// Adds the block's output, in `s.proj`, back to the residual stream.
    fn connect_out(&mut self, connect: &Connect) -> Result<()> {
        let t = self.batch.num_tokens();
        let hidden = self.weights.config().hidden_size as usize;
        match connect {
            Connect::Hyper(_) => self.hyper_combine()?,
            Connect::Norm(_) => {
                let s = &mut *self.s;
                for (x, p) in s.x[..t * hidden]
                    .iter_mut()
                    .zip(s.proj[..t * hidden].iter())
                {
                    *x += p;
                }
            }
        }
        Ok(())
    }

    /// Grouped-query attention over the pool; the output projection (and its bias) lands in
    /// `s.proj`.
    fn attention(&mut self, a: &AttentionBlock) -> Result<()> {
        let (weights, ops, layout, pool, batch) =
            (self.weights, self.ops, self.layout, self.pool, self.batch);
        let workers = &mut *self.workers;
        let s = &mut *self.s;
        let cfg = weights.config();
        let row_len = s.row_len;
        let hidden = cfg.hidden_size as usize;
        let q_dim = cfg.q_dim() as usize;
        let heads = cfg.num_attention_heads as usize;
        let kv_heads = cfg.num_kv_heads as usize;
        let head_dim = cfg.head_dim() as usize;
        let kv_dim = layout.token_elems();
        let group = heads / kv_heads;
        let b = layout.block_tokens as usize;
        let elem = layout.dtype.bytes();
        let half_split = weights.rope_pairing() == RopePairing::HalfSplit;
        let scale = a.scale;
        let rope_dims = a.rope_dims;
        let t = batch.num_tokens();
        let l = a.kv_layer as usize;

        // 1. Project the block's input to queries (and their gates), keys and values.
        let n = &s.n[..t * hidden];
        if a.output_gate {
            let r = s
                .rec
                .as_mut()
                .ok_or_else(|| fault("gated attention without its buffers".to_owned()))?;
            matmul(
                workers,
                ops,
                weights,
                &a.q,
                n,
                &mut r.packed[..t * 2 * q_dim],
                &mut s.row,
                row_len,
            )?;
            split_query_gate(
                &r.packed[..t * 2 * q_dim],
                head_dim,
                &mut s.q[..t * q_dim],
                &mut r.attn_gate[..t * q_dim],
            );
        } else {
            matmul(
                workers,
                ops,
                weights,
                &a.q,
                n,
                &mut s.q[..t * q_dim],
                &mut s.row,
                row_len,
            )?;
        }
        matmul(
            workers,
            ops,
            weights,
            &a.k,
            n,
            &mut s.k[..t * kv_dim],
            &mut s.row,
            row_len,
        )?;
        matmul(
            workers,
            ops,
            weights,
            &a.v,
            n,
            &mut s.v[..t * kv_dim],
            &mut s.row,
            row_len,
        )?;
        add_bias(&mut s.q[..t * q_dim], a.q_bias.as_ref());
        add_bias(&mut s.k[..t * kv_dim], a.k_bias.as_ref());
        add_bias(&mut s.v[..t * kv_dim], a.v_bias.as_ref());

        // 2. Head norms (if the block has them) and rotary embedding, then 3. store keys and
        // values.
        let tmp = &mut s.kv_head[..head_dim];
        for i in 0..t {
            let pos = batch.positions[i] as usize;
            let cs = &self.rope[pos * rope_dims..(pos + 1) * rope_dims];
            let turn = |head: &mut [f32]| {
                if rope_dims == head_dim {
                    ops::rope(head, cs, half_split);
                } else {
                    rotate_partial(head, cs);
                }
            };
            for head in s.q[i * q_dim..(i + 1) * q_dim].chunks_exact_mut(head_dim) {
                if let Some(w) = &a.q_norm {
                    tmp.copy_from_slice(head);
                    ops::rms_norm(ops, tmp, w, cfg.rms_norm_eps, head);
                }
                turn(head);
            }
            for head in s.k[i * kv_dim..(i + 1) * kv_dim].chunks_exact_mut(head_dim) {
                if let Some(w) = &a.k_norm {
                    tmp.copy_from_slice(head);
                    ops::rms_norm(ops, tmp, w, cfg.rms_norm_eps, head);
                }
                turn(head);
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

        // The indexer, if the block has one, chooses each token's positions (`sparse.rs`);
        // not when attention is dense by request.
        let indexer = a.indexer.as_ref().filter(|_| self.s.index.is_some());
        if let Some(x) = indexer {
            self.index_select(a, x)?;
        }
        let (workers, s) = (&mut *self.workers, &mut *self.s);

        // 4. Attention over the pool: one part for each head of keys of each token, over every
        // earlier position or the ones the indexer chose (in increasing order).
        let head_bytes = head_dim * elem;
        let group_dim = group * head_dim;
        let cap = s.att_cap;
        {
            let q = &s.q[..t * q_dim];
            let tables = &s.tables[..t];
            let chosen = match (indexer, &s.index) {
                (Some(_), Some(ix)) => Some((&ix.cells[..], &ix.lens[..], ix.cap)),
                _ => None,
            };
            let attn = Parted::new(&mut s.attn[..t * q_dim]);
            let kv_heads_buf = Parted::new(&mut s.kv_head[..]);
            let kv_bytes_buf = Parted::new(&mut s.kv_head_bytes[..]);
            let scores_buf = Parted::new(&mut s.scores[..]);
            let pool = &pool;
            workers.run(t * kv_heads, &|thread, part| {
                let (i, g) = (part / kv_heads, part % kv_heads);
                let (ctx, cells) = match chosen {
                    Some((cells, lens, stride)) => {
                        (lens[i], &cells[i * stride..i * stride + lens[i]])
                    }
                    None => (batch.positions[i] as usize + 1, &[][..]),
                };
                let at = |j: usize| {
                    if chosen.is_some() {
                        cells[j] as usize
                    } else {
                        j
                    }
                };
                let block_table = &batch.block_tables[tables[i].0 as usize..tables[i].1 as usize];
                // SAFETY: the four buffers of thread number `thread` are used by this part
                // alone while it runs, and heads `g * group..(g + 1) * group` of token `i`
                // are written by this part alone.
                let (out, kv_head, kv_bytes, scores) = unsafe {
                    (
                        attn.slice(i * q_dim + g * group_dim, group_dim),
                        kv_heads_buf.slice(thread * head_dim, head_dim),
                        kv_bytes_buf.slice(thread * head_bytes, head_bytes),
                        scores_buf.slice(thread * group * cap, group * cap),
                    )
                };
                out.fill(0.0);
                for j in 0..ctx {
                    let c = at(j);
                    let slot = block_table[c / b];
                    let off = layout.key_offset(l, c % b) + g * head_bytes;
                    pool.read(slot, off, kv_bytes);
                    decode_kv(layout.dtype, kv_bytes, kv_head);
                    for hh in 0..group {
                        let h = g * group + hh;
                        let q = &q[i * q_dim + h * head_dim..][..head_dim];
                        scores[hh * cap + j] = (ops.dot)(q, kv_head) * scale;
                    }
                }
                for hh in 0..group {
                    ops::softmax(&mut scores[hh * cap..hh * cap + ctx]);
                }
                for j in 0..ctx {
                    let c = at(j);
                    let slot = block_table[c / b];
                    let off = layout.value_offset(l, c % b) + g * head_bytes;
                    pool.read(slot, off, kv_bytes);
                    decode_kv(layout.dtype, kv_bytes, kv_head);
                    for hh in 0..group {
                        (ops.axpy)(
                            scores[hh * cap + j],
                            kv_head,
                            &mut out[hh * head_dim..(hh + 1) * head_dim],
                        );
                    }
                }
            });
        }

        // 5. The output gate, if the block has one, and the output projection.
        if a.output_gate {
            let r = s
                .rec
                .as_ref()
                .ok_or_else(|| fault("gated attention without its buffers".to_owned()))?;
            apply_output_gate(&mut s.attn[..t * q_dim], &r.attn_gate[..t * q_dim]);
        }
        let proj = &mut s.proj[..t * hidden];
        matmul(
            workers,
            ops,
            weights,
            &a.o,
            &s.attn[..t * q_dim],
            proj,
            &mut s.row,
            row_len,
        )?;
        add_bias(proj, a.o_bias.as_ref());
        Ok(())
    }

    /// The SwiGLU feed-forward; the output lands in `s.proj`.
    fn swiglu(&mut self, f: &SwiGluBlock) -> Result<()> {
        let hidden = self.weights.config().hidden_size as usize;
        let t = self.batch.num_tokens();
        let s = &mut *self.s;
        let mut bufs = FfnBufs {
            gate: &mut s.gate,
            up: &mut s.up,
            row: &mut s.row,
            row_len: s.row_len,
        };
        swiglu_rows(
            self.workers,
            self.ops,
            self.weights,
            f,
            &s.n[..t * hidden],
            &mut s.proj[..t * hidden],
            &mut bufs,
        )
    }

    /// A mixture of experts (see [`MoeBlock`]); the output lands in `s.proj`.
    ///
    /// The tokens are grouped by expert, so that each chosen expert's matrices are read once
    /// for all the tokens that chose it.
    fn moe(&mut self, m: &MoeBlock, bias: Option<&[f32]>) -> Result<()> {
        let (weights, ops) = (self.weights, self.ops);
        let workers = &mut *self.workers;
        let s = &mut *self.s;
        let hidden = weights.config().hidden_size as usize;
        let t = self.batch.num_tokens();
        let (e_count, k) = (m.experts.len(), m.experts_per_token);
        let ms = &mut s.moe;

        // 1. The router, and each token's choice.
        matmul(
            workers,
            ops,
            weights,
            &m.router,
            &s.n[..t * hidden],
            &mut ms.probs[..t * e_count],
            &mut s.row,
            s.row_len,
        )?;
        ms.starts.fill(0);
        for i in 0..t {
            let probs = &mut ms.probs[i * e_count..(i + 1) * e_count];

            let picks = &mut ms.picks[i * k..(i + 1) * k];
            let pick_weights = &mut ms.pick_weights[i * k..(i + 1) * k];
            if let Some(bias) = bias {
                let mut scores = [0.0; 256];
                for ((p, b), score) in probs.iter_mut().zip(bias).zip(&mut scores) {
                    *p = ops::sigmoid(*p);
                    *score = *p + b;
                }
                choose_experts(&scores, picks, pick_weights);
                for (w, id) in pick_weights.iter_mut().zip(picks.iter()) {
                    *w = probs[*id as usize];
                }
            } else {
                ops::softmax(probs);
                choose_experts(probs, picks, pick_weights);
            }
            if m.normalize_weights {
                // As llama.cpp: the sum held at least 2^-14, the smallest normal half float.
                let sum = pick_weights.iter().sum::<f32>().max(6.103_515_6e-5);
                pick_weights.iter_mut().for_each(|w| *w /= sum);
            }
            if m.weights_scale != 1.0 {
                pick_weights.iter_mut().for_each(|w| *w *= m.weights_scale);
            }
            for &e in picks.iter() {
                ms.starts[e as usize + 1] += 1;
            }
        }
        // 2. The tokens grouped by expert.
        for e in 0..e_count {
            ms.starts[e + 1] += ms.starts[e];
        }
        ms.cursor.copy_from_slice(&ms.starts[..e_count]);
        for i in 0..t {
            for j in 0..k {
                let e = ms.picks[i * k + j] as usize;
                let at = ms.cursor[e];
                ms.order[at] = i as u32;
                ms.order_weights[at] = ms.pick_weights[i * k + j];
                ms.cursor[e] += 1;
            }
        }

        // 3. Each chosen expert on its tokens, added to theirs with its weight.
        let proj = &mut s.proj[..t * hidden];
        proj.fill(0.0);
        let mut bufs = FfnBufs {
            gate: &mut s.gate,
            up: &mut s.up,
            row: &mut s.row,
            row_len: s.row_len,
        };
        for (e, expert) in m.experts.iter().enumerate() {
            let (first, end) = (ms.starts[e], ms.starts[e + 1]);
            let c = end - first;
            if c == 0 {
                continue;
            }
            for (r, &i) in ms.order[first..end].iter().enumerate() {
                let i = i as usize;
                ms.input[r * hidden..(r + 1) * hidden]
                    .copy_from_slice(&s.n[i * hidden..(i + 1) * hidden]);
            }
            swiglu_rows(
                workers,
                ops,
                weights,
                expert,
                &ms.input[..c * hidden],
                &mut ms.output[..c * hidden],
                &mut bufs,
            )?;
            for r in 0..c {
                let i = ms.order[first + r] as usize;
                (ops.axpy)(
                    ms.order_weights[first + r],
                    &ms.output[r * hidden..(r + 1) * hidden],
                    &mut proj[i * hidden..(i + 1) * hidden],
                );
            }
        }

        // 4. The shared expert, if there is one, weighted by its own gate.
        if let Some(shared) = &m.shared {
            swiglu_rows(
                workers,
                ops,
                weights,
                &shared.ffn,
                &s.n[..t * hidden],
                &mut ms.output[..t * hidden],
                &mut bufs,
            )?;
            for i in 0..t {
                let r = i * hidden..(i + 1) * hidden;
                let g = if bias.is_some() {
                    1.0
                } else {
                    qwen4::shared_gate(ops, &shared.gate, &s.n[r.clone()])
                };
                (ops.axpy)(g, &ms.output[r.clone()], &mut proj[r]);
            }
        }
        Ok(())
    }
}

/// The buffers a SwiGLU feed-forward works in.
struct FfnBufs<'a> {
    gate: &'a mut [f32],
    up: &'a mut [f32],
    row: &'a mut [f32],
    row_len: usize,
}

/// `out = down(silu(gate(xs)) * up(xs))` for every row of `xs`.
fn swiglu_rows(
    workers: &mut Workers,
    ops: &Ops,
    weights: &ModelWeights,
    f: &SwiGluBlock,
    xs: &[f32],
    out: &mut [f32],
    bufs: &mut FfnBufs<'_>,
) -> Result<()> {
    let inter = f.gate.rows;
    let t = xs.len() / f.gate.cols;
    let row_len = bufs.row_len;
    matmul(
        workers,
        ops,
        weights,
        &f.gate,
        xs,
        &mut bufs.gate[..t * inter],
        bufs.row,
        row_len,
    )?;
    matmul(
        workers,
        ops,
        weights,
        &f.up,
        xs,
        &mut bufs.up[..t * inter],
        bufs.row,
        row_len,
    )?;
    {
        let up = &bufs.up[..t * inter];
        let gate = Parted::new(&mut bufs.gate[..t * inter]);
        workers.run(t, &|_, i| {
            // SAFETY: token `i`'s row belongs to this part alone.
            let gate = unsafe { gate.slice(i * inter, inter) };
            ops::swiglu(gate, &up[i * inter..(i + 1) * inter]);
        });
    }
    matmul(
        workers,
        ops,
        weights,
        &f.down,
        &bufs.gate[..t * inter],
        out,
        bufs.row,
        row_len,
    )
}

/// The `picks.len()` largest of `probs`, largest first (the lower index first among equals),
/// and their values. A NaN is chosen only where nothing else is left, so that it reaches the
/// output rather than being hidden.
fn choose_experts(probs: &[f32], picks: &mut [u32], weights: &mut [f32]) {
    for j in 0..picks.len() {
        let mut best: Option<usize> = None;
        for (e, &p) in probs.iter().enumerate() {
            if picks[..j].contains(&(e as u32)) {
                continue;
            }
            // Replaced only by a larger value: never by a NaN, nor by an equal one.
            if best.is_none_or(|b| p > probs[b]) {
                best = Some(e);
            }
        }
        let b = best.expect("fewer experts chosen than there are");
        picks[j] = b as u32;
        weights[j] = probs[b];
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
        check_batch(
            batch,
            &self.opts,
            self.weights.config().vocab_size,
            pool.slots(),
        )?;
        // Qwen4: the rows' state slots are checked before anything changes, then the slots that
        // start afresh are cleared. A batch that fails after that leaves its slots unusable.
        // Then every row the batch reads from the embedding tables is hinted to the OS, so their
        // page faults overlap: the n-gram rows are read only in the PLE layer, after layer 0.
        let weights = &*self.weights;
        if let Some(r) = self.scratch.rec.as_mut() {
            r.check(batch)?;
            r.start(batch);
            if let Some(q) = &weights.config().qwen4 {
                let rows = r.hash_ple(q, batch);
                if let Some(p) = weights.layers().iter().find_map(|l| l.ple.as_ref()) {
                    self.advice.advise(weights, &p.table, rows, Table::Ngram);
                }
            }
        }
        if let Some(k) = self.scratch.kimi.as_mut() {
            k.start(batch)?;
        }
        self.advice
            .advise(weights, weights.embed(), &batch.token_ids, Table::Embedding);
        let result = self.forward(batch, &pool, out);
        if let Some(k) = self.scratch.kimi.as_mut() {
            if result.is_ok() {
                k.book.finish();
            } else {
                k.book.abandon(batch);
            }
        }
        if let Some(r) = self.scratch.rec.as_mut() {
            match &result {
                Ok(()) => r.finish(),
                Err(_) => r.abandon(batch),
            }
        }
        result?;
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

impl CpuBackend {
    /// The forward pass of a checked batch: logits and sampled tokens of its decode rows.
    fn forward(
        &mut self,
        batch: &ExecutionBatch,
        pool: &SharedPool,
        out: &mut ExecutionResult,
    ) -> Result<()> {
        let weights = &*self.weights;
        let cfg = weights.config();
        let ops = &self.ops;
        let layout = &self.layout;
        let workers = &mut self.workers;
        let s = &mut self.scratch;
        let row_len = s.row_len;
        let hidden = cfg.hidden_size as usize;
        let t = batch.num_tokens();
        for (r, row) in batch.rows().enumerate() {
            let table = (
                batch.block_table_offsets[r],
                batch.block_table_offsets[r + 1],
            );
            s.tables[row.tokens].fill(table);
        }

        // Embeddings: the residual stream, or with hyper-connections a copy in every stream.
        let embed = weights.embed();
        let into = match weights.residual() {
            Residual::Single => &mut s.x,
            Residual::Hyper { .. } => &mut s.n,
        };
        for (i, &id) in batch.token_ids.iter().enumerate() {
            dequantize_row(
                embed.dtype,
                weights.row_bytes(embed, id as usize),
                &mut into[i * hidden..(i + 1) * hidden],
            )?;
        }
        if let Residual::Hyper { .. } = weights.residual() {
            let r = s
                .rec
                .as_ref()
                .ok_or_else(|| fault("hyper-connections without their buffers".to_owned()))?;
            r.expand(hidden, t, &s.n, &mut s.x);
        }

        {
            let mut pass = Pass {
                weights,
                ops,
                layout,
                workers: &mut *workers,
                s: &mut *s,
                pool,
                batch,
                rope: &self.rope,
            };
            for layer in weights.layers() {
                if let Some(p) = &layer.ple {
                    pass.ple(p)?;
                }
                pass.connect_in(&layer.mixer_in)?;
                match &layer.mixer {
                    Mixer::Attention(a) => pass.attention(a)?,
                    Mixer::Kimi(k) => pass.kimi(k)?,
                    Mixer::DeltaNet(d) => pass.delta_net(d)?,
                }
                pass.connect_out(&layer.mixer_in)?;
                pass.connect_in(&layer.ffn_in)?;
                match &layer.ffn {
                    FeedForward::SwiGlu(f) => pass.swiglu(f)?,
                    FeedForward::Moe(m) => pass.moe(
                        m,
                        match &layer.mixer {
                            Mixer::Kimi(k) => Some(&k.bias),
                            _ => None,
                        },
                    )?,
                }
                pass.connect_out(&layer.ffn_in)?;
            }
            // The head of a hyper-connected model is a mix of the decode tokens' streams.
            if let Head::Hyper(h) = weights.head() {
                let decode = batch.num_decode_seqs as usize;
                pass.hyper_mix(h, t - decode, decode)?;
            }
        }

        // Logits and the chosen token, for decode rows. Their tokens are the batch's last ones,
        // one per row.
        let decode = batch.num_decode_seqs as usize;
        let rows = batch.num_rows();
        let vocab = cfg.vocab_size as usize;
        let first_token = t - decode;
        if let Head::Norm(final_norm) = weights.head() {
            for d in 0..decode {
                let i = first_token + d;
                ops::rms_norm(
                    ops,
                    &s.x[i * hidden..(i + 1) * hidden],
                    final_norm,
                    cfg.rms_norm_eps,
                    &mut s.n[d * hidden..(d + 1) * hidden],
                );
            }
        }
        matmul(
            workers,
            ops,
            weights,
            weights.output(),
            &s.n[..decode * hidden],
            &mut s.logits[..decode * vocab],
            &mut s.row,
            row_len,
        )?;
        self.last_rows = rows;
        self.last_decode = decode;
        for d in 0..decode {
            let token = argmax(NAME, &s.logits[d * vocab..(d + 1) * vocab])?;
            out.sampled_tokens.push(((rows - decode + d) as u64, token));
        }
        Ok(())
    }
}
