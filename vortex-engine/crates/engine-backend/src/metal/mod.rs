//! The Metal backend, for Apple-silicon GPUs.
//!
//! The forward pass is the CPU reference's ([`crate::cpu`]), step for step, with each step a
//! kernel from `shaders/metal`:
//!
//! | step | kernel |
//! | :--- | :--- |
//! | residual add and RMS norm | `fused_rmsnorm_residual` |
//! | every matrix product, from the stored weight format | `fused_dequant_gemv_<format>` |
//! | rotary embedding of queries and keys | `rope_inplace` |
//! | keys and values into the paged pool | `kv_store` |
//! | attention over the pool, through the block tables | `paged_attention_v2`, `paged_attention_combine` |
//! | the feed-forward activation | `swiglu` |
//!
//! The kernels are compiled from source when the backend is built; one that fails is
//! [`EngineError::ShaderCompile`]. A batch is one command buffer, and the call returns when the
//! GPU has finished it.
//!
//! # Unified memory
//!
//! Nothing is copied to the GPU. The model file's memory mapping is the weights buffer, and the
//! KV pool is a page-aligned host allocation ([`SharedPool`]) that is also the GPU's pool
//! buffer, so tier 0 and tier 1 of the cache are the same physical memory and a block read
//! back from NVMe lands where the kernels read it. That is why the block copies of
//! [`ComputeBackend`] are plain host copies here, done when they return.
//!
//! Token embeddings are looked up on the host, straight into the shared activation buffer, and
//! the next token is chosen on the host from the shared logits buffer, by the same code as the
//! CPU backend (so a NaN is reported the same way).
//!
//! # Attention in segments
//!
//! A token's context is cut into segments (`Segments`) that the GPU computes side by side,
//! each to a partial result that a second kernel combines. A batch of few tokens gets many
//! short segments, so that one decode token over a long context keeps the GPU busy; a batch
//! of many tokens gets one segment per token and no second kernel. The partial results live
//! in a buffer made once, `PARTIAL_SLOTS_PER_TOKEN` segments for every token of the largest
//! batch.
//!
//! # Not yet done
//!
//! The matrix-product kernels use one thread per output element and decode the weight row for
//! every token of a prefill batch; `f32`, `f16` and `bf16` weights are read a byte at a time so
//! that an unaligned tensor is not a special case. Both are correct and neither is fast.

mod gpu;

use crate::batch::{check_batch, check_slot};
use crate::dequant::dequantize_row;
use crate::kv::{HostKvStore, KvDtype, KvLayout, SharedPool};
use crate::model::{Matrix, ModelWeights, RopePairing};
use crate::rope::rope_table;
use crate::{BackendOptions, BufferHandle, ComputeBackend, FenceId, argmax};
use engine_core::{EngineError, Result};
use engine_proto::{ExecutionBatch, ExecutionResult};
use engine_weights::Dtype;
use gpu::{Buf, Gpu, Grid, Kernel, Pass, fault};
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Instant;

const NAME: &str = "metal";

/// The largest head the attention kernel has room for (`MAX_HEAD_DIM` in the shader).
const MAX_HEAD_DIM: u32 = 256;

/// Output dimensions one thread of the attention kernel can own (`MAX_LANE_DIMS` in the
/// shader): a head of `head_dim` needs `head_dim / width` of them.
const MAX_LANE_DIMS: u32 = 8;

/// The shortest segment worth a threadgroup of its own, where a context is cut at all
/// (`CHUNK` in the shader: one round of the kernel's loop). A multiple of both block sizes.
const MIN_SEG_TOKENS: u32 = 64;

/// Segments the partial buffer holds for every token of the largest batch.
const PARTIAL_SLOTS_PER_TOKEN: usize = 2;

/// How a batch's attention is cut up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Segments {
    /// Positions per segment: a multiple of the block size, and of [`MIN_SEG_TOKENS`] where
    /// there is more than one segment.
    seg_tokens: u32,
    /// Segments of the longest context in the batch. 1: the kernel writes the output itself.
    segs: u32,
}

impl Segments {
    /// For a batch of `tokens` tokens whose longest context is `longest` positions, with room
    /// for `slots` partial results: as many segments per token as there is room for, each a
    /// whole number of the kernel's rounds.
    fn for_batch(tokens: usize, longest: u32, block_tokens: u32, slots: usize) -> Segments {
        let room = u32::try_from(slots / tokens.max(1))
            .unwrap_or(u32::MAX)
            .max(1);
        let wanted = room.min(longest.div_ceil(MIN_SEG_TOKENS)).max(1);
        let seg_tokens = if wanted == 1 {
            longest.next_multiple_of(block_tokens)
        } else {
            longest.div_ceil(wanted).next_multiple_of(MIN_SEG_TOKENS)
        };
        Segments {
            seg_tokens,
            segs: longest.div_ceil(seg_tokens).max(1),
        }
    }
}

// The parameter structs of the kernels; the shaders declare the same fields in the same order.

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    hidden: u32,
    src_first: u32,
    dst_first: u32,
    has_delta: u32,
    width: u32,
    weight_offset: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopeParams {
    heads: u32,
    head_dim: u32,
    half_split: u32,
    tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvParams {
    weight_offset: u64,
    rows: u32,
    cols: u32,
    row_bytes: u32,
    tokens: u32,
    has_bias: u32,
    bias_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnParams {
    slot_bytes: u64,
    key_base: u64,
    value_base: u64,
    token_bytes: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    block_tokens: u32,
    f16: u32,
    width: u32,
    tokens: u32,
    scale: f32,
    seg_tokens: u32,
    segs: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KvStoreParams {
    slot_bytes: u64,
    key_base: u64,
    value_base: u64,
    token_bytes: u32,
    kv_dim: u32,
    block_tokens: u32,
    f16: u32,
    tokens: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<NormParams>() == 32);
const _: () = assert!(size_of::<RopeParams>() == 16);
const _: () = assert!(size_of::<GemvParams>() == 32);
const _: () = assert!(size_of::<AttnParams>() == 72);
const _: () = assert!(size_of::<KvStoreParams>() == 48);

fn gemv_kernel(dtype: Dtype) -> Result<Kernel> {
    Ok(match dtype {
        Dtype::F32 => Kernel::GemvF32,
        Dtype::F16 => Kernel::GemvF16,
        Dtype::BF16 => Kernel::GemvBf16,
        Dtype::Q4_0 => Kernel::GemvQ4_0,
        Dtype::Q5_0 => Kernel::GemvQ5_0,
        Dtype::Q8_0 => Kernel::GemvQ8_0,
        Dtype::Q4_K => Kernel::GemvQ4K,
        Dtype::Q6_K => Kernel::GemvQ6K,
        other => {
            return Err(EngineError::Unsupported(format!(
                "the Metal backend has no kernel for weight format {other}"
            )));
        }
    })
}

/// Where each layer's vectors are in the vectors buffer, in floats.
struct LayerVectors {
    attn_norm: u32,
    ffn_norm: u32,
    q_bias: Option<u32>,
    k_bias: Option<u32>,
    v_bias: Option<u32>,
    o_bias: Option<u32>,
}

/// The buffers of the forward pass, all made when the backend is built.
struct Buffers {
    /// The residual stream: one row of `hidden` per token.
    x: Buf,
    /// Normalised input of the current sub-layer.
    n: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    /// Attention output before the output projection.
    attn: Buf,
    /// The segments' partial attention results: per (token, head, segment), the largest
    /// score, the sum of the weights and the weighted values (`head_dim + 2` floats).
    partial: Buf,
    /// Output of a projection back into the residual stream.
    proj: Buf,
    gate: Buf,
    up: Buf,
    /// Logits of the last batch's decode rows: one row of `vocab` each.
    logits: Buf,
    positions: Buf,
    slot_mapping: Buf,
    /// Per token: where its row's block table starts in `block_tables`.
    table_offsets: Buf,
    block_tables: Buf,
    rope: Buf,
    /// Norm weights and biases, as `f32`.
    vectors: Buf,
}

pub struct MetalBackend {
    // The two buffers that wrap memory owned further down are declared, and so dropped, first.
    pool_buf: Option<Buf>,
    weights_buf: Buf,
    bufs: Buffers,
    gpu: Gpu,
    pool: Option<SharedPool>,
    weights: Arc<ModelWeights>,
    opts: BackendOptions,
    layout: KvLayout,
    layer_vectors: Vec<LayerVectors>,
    final_norm: u32,
    /// Entries `block_tables` has room for.
    table_capacity: usize,
    /// (token, segment) pairs `bufs.partial` has room for.
    partial_slots: usize,
    /// Rows of the last batch, and how many of the last were decode rows.
    last_rows: usize,
    last_decode: usize,
}

impl MetalBackend {
    /// A backend for `weights` on the system's GPU.
    pub fn new(weights: Arc<ModelWeights>, opts: BackendOptions) -> Result<MetalBackend> {
        let cfg = weights.config();
        opts.validate(cfg.max_position_embeddings)?;
        let layout = KvLayout::for_model(cfg, opts.block_tokens, opts.kv_dtype)?;
        if cfg.head_dim() > MAX_HEAD_DIM {
            return Err(EngineError::Unsupported(format!(
                "attention heads of {} dimensions; the Metal attention kernel is built for up \
                 to {MAX_HEAD_DIM}",
                cfg.head_dim()
            )));
        }
        for m in weights.matrices() {
            gemv_kernel(m.dtype)?;
        }
        let gpu = Gpu::new()?;
        let width = gpu.width(Kernel::Attention) as u32;
        if cfg.head_dim() > width * MAX_LANE_DIMS {
            return Err(EngineError::Unsupported(format!(
                "attention heads of {} dimensions on `{}`, whose kernels run {width} threads \
                 abreast; the Metal attention kernel is built for up to {MAX_LANE_DIMS} \
                 dimensions a thread",
                cfg.head_dim(),
                gpu.name()
            )));
        }

        // The model file, shared as it is mapped. A mapping covers whole pages, so its length
        // rounded up to a page is still mapped (the tail past the end of the file reads as
        // zeros).
        let file = weights.file_bytes();
        let page = gpu.page_size();
        let base = NonNull::new(file.as_ptr().cast_mut())
            .ok_or_else(|| fault("the model file is not mapped".into()))?;
        // SAFETY: `weights` holds the mapping and is dropped after `weights_buf` (field order);
        // no kernel writes to this buffer.
        let weights_buf = unsafe { gpu.wrap(base, file.len().div_ceil(page) * page)? };

        let hidden = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let kv_dim = layout.token_elems();
        let t = opts.max_batch_tokens;
        let rows = opts.max_batch_rows;
        let table_capacity = rows * opts.max_context.div_ceil(opts.block_tokens as usize);
        let partial_slots = t * PARTIAL_SLOTS_PER_TOKEN;
        let heads = cfg.num_attention_heads as usize;

        let mut vectors: Vec<f32> = Vec::new();
        let mut put = |v: &[f32]| -> Result<u32> {
            let at = u32::try_from(vectors.len())
                .map_err(|_| fault("the model's vectors do not fit a 32-bit offset".into()))?;
            vectors.extend_from_slice(v);
            Ok(at)
        };
        let mut layer_vectors = Vec::with_capacity(weights.layers().len());
        for lw in weights.layers() {
            let bias = |put: &mut dyn FnMut(&[f32]) -> Result<u32>, b: &Option<Vec<f32>>| {
                b.as_deref().map(put).transpose()
            };
            layer_vectors.push(LayerVectors {
                attn_norm: put(&lw.attn_norm)?,
                ffn_norm: put(&lw.ffn_norm)?,
                q_bias: bias(&mut put, &lw.q_bias)?,
                k_bias: bias(&mut put, &lw.k_bias)?,
                v_bias: bias(&mut put, &lw.v_bias)?,
                o_bias: bias(&mut put, &lw.o_bias)?,
            });
        }
        let final_norm = put(weights.final_norm())?;
        let rope = rope_table(cfg.rope_theta, cfg.head_dim() as usize, opts.max_context);

        let floats = |count: usize| gpu.alloc(count * 4);
        let filled = |values: &[f32]| -> Result<Buf> {
            let buf = gpu.alloc(values.len() * 4)?;
            // SAFETY: a new buffer nothing else refers to; no kernel is running.
            unsafe { buf.view_mut::<f32>(values.len()) }.copy_from_slice(values);
            Ok(buf)
        };
        let bufs = Buffers {
            x: floats(t * hidden)?,
            n: floats(t * hidden)?,
            q: floats(t * hidden)?,
            k: floats(t * kv_dim)?,
            v: floats(t * kv_dim)?,
            attn: floats(t * hidden)?,
            partial: floats(partial_slots * heads * (cfg.head_dim() as usize + 2))?,
            proj: floats(t * hidden)?,
            gate: floats(t * inter)?,
            up: floats(t * inter)?,
            logits: floats(rows * cfg.vocab_size as usize)?,
            positions: gpu.alloc(t * 4)?,
            slot_mapping: gpu.alloc(t * 4)?,
            table_offsets: gpu.alloc(t * 4)?,
            block_tables: gpu.alloc(table_capacity * 4)?,
            rope: filled(&rope)?,
            vectors: filled(&vectors)?,
        };
        Ok(MetalBackend {
            pool_buf: None,
            weights_buf,
            bufs,
            gpu,
            pool: None,
            weights,
            opts,
            layout,
            layer_vectors,
            final_norm,
            table_capacity,
            partial_slots,
            last_rows: 0,
            last_decode: 0,
        })
    }

    /// The GPU's name, as the system reports it.
    pub fn device_name(&self) -> &str {
        self.gpu.name()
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

    /// The tier-0 store to give `engine_kv::KvCache`, once the pool exists. It is host memory:
    /// the GPU reads the same pages.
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

    /// Encodes `y[t] = m . x[t] (+ bias)` for `tokens` tokens.
    fn gemv(
        &self,
        pass: &Pass<'_>,
        m: &Matrix,
        x: &Buf,
        y: &Buf,
        bias: Option<u32>,
        tokens: usize,
    ) -> Result<()> {
        let params = GemvParams {
            weight_offset: m.offset as u64,
            rows: m.rows as u32,
            cols: m.cols as u32,
            row_bytes: m.row_bytes as u32,
            tokens: tokens as u32,
            has_bias: u32::from(bias.is_some()),
            bias_offset: bias.unwrap_or(0),
        };
        pass.run(
            gemv_kernel(m.dtype)?,
            &params,
            &[
                (&self.weights_buf, 0),
                (x, 0),
                (y, 0),
                (&self.bufs.vectors, 0),
            ],
            Grid::Threads(m.rows, tokens, 1),
        );
        Ok(())
    }

    /// Encodes the whole forward pass of a checked batch whose host-side inputs are in place.
    fn encode(&self, pass: &Pass<'_>, batch: &ExecutionBatch, pool_buf: &Buf) -> Result<()> {
        let cfg = self.weights.config();
        let b = &self.bufs;
        let layout = &self.layout;
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim();
        let kv_dim = layout.token_elems();
        let t = batch.num_tokens();
        let f16 = u32::from(layout.dtype == KvDtype::F16);
        let half_split = u32::from(self.weights.rope_pairing() == RopePairing::HalfSplit);
        let slot_bytes = self.pool()?.slot_bytes() as u64;
        // The same cut for every layer: it depends on the batch alone.
        let longest = batch.positions.iter().max().map_or(1, |&p| p + 1);
        let cut = Segments::for_batch(t, longest, layout.block_tokens, self.partial_slots);

        let norm = |first: usize, count: usize, to: usize, has_delta: bool, weight: u32| {
            let params = NormParams {
                hidden,
                src_first: first as u32,
                dst_first: to as u32,
                has_delta: u32::from(has_delta),
                width: self.gpu.width(Kernel::Norm) as u32,
                weight_offset: weight,
                eps: cfg.rms_norm_eps,
                _pad: 0,
            };
            pass.run(
                Kernel::Norm,
                &params,
                &[(&b.x, 0), (&b.proj, 0), (&b.n, 0), (&b.vectors, 0)],
                Grid::Groups(count, 1, 1),
            );
        };
        let rope = |values: &Buf, heads: u32| {
            let params = RopeParams {
                heads,
                head_dim,
                half_split,
                tokens: t as u32,
            };
            pass.run(
                Kernel::Rope,
                &params,
                &[(values, 0), (&b.rope, 0), (&b.positions, 0)],
                Grid::Threads(head_dim as usize / 2, heads as usize, t),
            );
        };

        for (l, (lw, lv)) in self
            .weights
            .layers()
            .iter()
            .zip(&self.layer_vectors)
            .enumerate()
        {
            // The first layer has no projection to add; every later norm adds the previous
            // sub-layer's output to the residual stream first.
            norm(0, t, 0, l > 0, lv.attn_norm);
            self.gemv(pass, &lw.q, &b.n, &b.q, lv.q_bias, t)?;
            self.gemv(pass, &lw.k, &b.n, &b.k, lv.k_bias, t)?;
            self.gemv(pass, &lw.v, &b.n, &b.v, lv.v_bias, t)?;
            rope(&b.q, heads);
            rope(&b.k, kv_heads);

            let (key_base, value_base) = (
                layout.key_offset(l, 0) as u64,
                layout.value_offset(l, 0) as u64,
            );
            let store = KvStoreParams {
                slot_bytes,
                key_base,
                value_base,
                token_bytes: layout.token_bytes() as u32,
                kv_dim: kv_dim as u32,
                block_tokens: layout.block_tokens,
                f16,
                tokens: t as u32,
                _pad: 0,
            };
            pass.run(
                Kernel::KvStore,
                &store,
                &[(&b.k, 0), (&b.v, 0), (pool_buf, 0), (&b.slot_mapping, 0)],
                Grid::Threads(kv_dim, t, 1),
            );
            let attention = AttnParams {
                slot_bytes,
                key_base,
                value_base,
                token_bytes: layout.token_bytes() as u32,
                heads,
                kv_heads,
                head_dim,
                block_tokens: layout.block_tokens,
                f16,
                width: self.gpu.width(Kernel::Attention) as u32,
                tokens: t as u32,
                scale: 1.0 / (head_dim as f32).sqrt(),
                seg_tokens: cut.seg_tokens,
                segs: cut.segs,
                _pad: 0,
            };
            pass.run(
                Kernel::Attention,
                &attention,
                &[
                    (&b.q, 0),
                    (&b.attn, 0),
                    (pool_buf, 0),
                    (&b.positions, 0),
                    (&b.table_offsets, 0),
                    (&b.block_tables, 0),
                    (&b.partial, 0),
                ],
                Grid::Groups(cut.segs as usize, heads as usize, t),
            );
            if cut.segs > 1 {
                pass.run(
                    Kernel::AttentionCombine,
                    &attention,
                    &[(&b.partial, 0), (&b.attn, 0), (&b.positions, 0)],
                    Grid::Threads(head_dim as usize, heads as usize, t),
                );
            }

            self.gemv(pass, &lw.o, &b.attn, &b.proj, lv.o_bias, t)?;
            norm(0, t, 0, true, lv.ffn_norm);
            self.gemv(pass, &lw.gate, &b.n, &b.gate, None, t)?;
            self.gemv(pass, &lw.up, &b.n, &b.up, None, t)?;
            let count = (t * cfg.intermediate_size as usize) as u32;
            pass.run(
                Kernel::Swiglu,
                &count,
                &[(&b.gate, 0), (&b.up, 0)],
                Grid::Threads(count as usize, 1, 1),
            );
            self.gemv(pass, &lw.down, &b.gate, &b.proj, None, t)?;
        }

        // Logits, for decode rows: their tokens are the batch's last ones, one per row. The
        // norm adds the last layer's feed-forward output for those tokens (the others' keys
        // and values are already in the pool, which is all a prefill token is for).
        let decode = batch.num_decode_seqs as usize;
        if decode > 0 {
            norm(t - decode, decode, 0, true, self.final_norm);
            self.gemv(pass, self.weights.output(), &b.n, &b.logits, None, decode)?;
        }
        Ok(())
    }
}

impl ComputeBackend for MetalBackend {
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
        let pool = SharedPool::new(slots, block_bytes)?;
        // SAFETY: the pool's memory is aligned to, and a multiple of, 16 KiB, which every
        // page size macOS uses divides; `pool` is stored below and dropped after `pool_buf`
        // (field order).
        self.pool_buf = Some(unsafe { self.gpu.wrap(pool.base(), pool.total_bytes())? });
        self.pool = Some(pool);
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
        // is inside the slot (checked above), and host memory outside the pool cannot overlap
        // it. No kernel is running: a batch is waited for before `execute_batch_into` returns.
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
        // inside the slot (checked above); no kernel is running.
        unsafe { std::ptr::copy_nonoverlapping(pool.slot_ptr(src_slot).as_ptr(), dst_ram, len) };
        Ok(FenceId(0))
    }

    /// The copies are host copies that finish before they return, so every fence has signalled.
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
        let pool = self.pool()?;
        let pool_buf = self
            .pool_buf
            .as_ref()
            .ok_or_else(|| fault("the KV pool has not been allocated".to_owned()))?;
        let cfg = self.weights.config();
        check_batch(batch, &self.opts, cfg.vocab_size, pool.slots())?;
        if batch.block_tables.len() > self.table_capacity {
            return Err(EngineError::Protocol(format!(
                "execution batch: block tables of {} entries, the backend was built for {}",
                batch.block_tables.len(),
                self.table_capacity
            )));
        }

        // The batch's index arrays and the token embeddings, written where the kernels read.
        let t = batch.num_tokens();
        let hidden = cfg.hidden_size as usize;
        let b = &self.bufs;
        // SAFETY: all five views: no kernel is running, since the previous batch was waited
        // for, and each buffer has exactly one view, alive only inside this block.
        unsafe {
            b.positions
                .view_mut::<u32>(t)
                .copy_from_slice(&batch.positions);
            b.slot_mapping
                .view_mut::<u32>(t)
                .copy_from_slice(&batch.slot_mapping);
            b.block_tables
                .view_mut::<u32>(batch.block_tables.len())
                .copy_from_slice(&batch.block_tables);
            let offsets = b.table_offsets.view_mut::<u32>(t);
            for (r, row) in batch.rows().enumerate() {
                offsets[row.tokens].fill(batch.block_table_offsets[r]);
            }
            let x = b.x.view_mut::<f32>(t * hidden);
            let embed = self.weights.embed();
            for (i, &id) in batch.token_ids.iter().enumerate() {
                dequantize_row(
                    embed.dtype,
                    self.weights.row_bytes(embed, id as usize),
                    &mut x[i * hidden..(i + 1) * hidden],
                )?;
            }
        }

        // The pool releases the temporary objects Metal makes while a command buffer is built.
        objc2::rc::autoreleasepool(|_| -> Result<()> {
            let pass = self.gpu.pass()?;
            self.encode(&pass, batch, pool_buf)?;
            pass.finish()?;
            Ok(())
        })?;

        let decode = batch.num_decode_seqs as usize;
        let rows = batch.num_rows();
        let vocab = cfg.vocab_size as usize;
        // SAFETY: the pass has finished, and nothing else views the logits.
        let logits = unsafe { self.bufs.logits.view::<f32>(decode * vocab) };
        self.last_rows = rows;
        self.last_decode = decode;
        for d in 0..decode {
            let token = argmax(NAME, &logits[d * vocab..(d + 1) * vocab])?;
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
        // SAFETY: no kernel runs outside `execute_batch_into`, which needs `&mut self`.
        let all = unsafe { self.bufs.logits.view::<f32>(self.last_decode * vocab) };
        Some(&all[d * vocab..(d + 1) * vocab])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_of_few_tokens_gets_many_segments_and_a_full_one_gets_one() {
        let slots = 576 * PARTIAL_SLOTS_PER_TOKEN;
        // One decode token over 4,040 positions: 64 segments of 64.
        let one = Segments::for_batch(1, 4040, 16, slots);
        assert_eq!((one.seg_tokens, one.segs), (64, 64));
        // Eight decode rows: still as many as the context is worth.
        assert_eq!(Segments::for_batch(8, 4040, 16, slots), one);
        // A prefill chunk of 512 tokens: two segments each is what there is room for.
        let prefill = Segments::for_batch(512, 4040, 16, slots);
        assert_eq!((prefill.seg_tokens, prefill.segs), (2048, 2));
        // The largest batch: one segment, so the kernel writes the output itself.
        let full = Segments::for_batch(576, 4040, 16, 576);
        assert_eq!((full.seg_tokens, full.segs), (4048, 1));
        // A context of one round or less is one segment however few the tokens.
        assert_eq!(Segments::for_batch(1, 64, 32, slots).segs, 1);
        let two = Segments::for_batch(1, 100, 32, slots);
        assert_eq!((two.seg_tokens, two.segs), (64, 2));
        assert_eq!(
            Segments::for_batch(1, 1, 16, slots),
            Segments {
                seg_tokens: 16,
                segs: 1
            }
        );
    }

    #[test]
    fn segments_cover_the_context_and_fit_the_partial_buffer() {
        for block_tokens in [16, 32] {
            for tokens in [1usize, 2, 7, 64, 511, 576] {
                for slots in [576usize, 1152, 5000] {
                    for longest in (1..=9000u32).step_by(37).chain([64, 65, 128, 4096, 32768]) {
                        let cut = Segments::for_batch(tokens, longest, block_tokens, slots);
                        let what = format!("{tokens} tokens, {longest} positions: {cut:?}");
                        assert_eq!(cut.seg_tokens % block_tokens, 0, "{what}");
                        assert!(cut.segs >= 1, "{what}");
                        assert!(
                            cut.segs as u64 * cut.seg_tokens as u64 >= longest as u64,
                            "{what}"
                        );
                        // No segment is empty for the longest context.
                        assert!((cut.segs - 1) * cut.seg_tokens < longest, "{what}");
                        assert!(tokens * cut.segs as usize <= slots.max(tokens), "{what}");
                        if cut.segs > 1 {
                            assert_eq!(cut.seg_tokens % MIN_SEG_TOKENS, 0, "{what}");
                        }
                    }
                }
            }
        }
    }
}
