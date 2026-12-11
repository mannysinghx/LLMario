//! The Vulkan backend: any GPU with a Vulkan 1.3 driver (Linux, Windows; macOS through
//! MoltenVK).
//!
//! The forward pass is the CPU reference's ([`crate::cpu`]), step for step, with each step a
//! kernel from `shaders/vulkan`, the same steps as the Metal backend's. The kernels are GLSL
//! compiled to SPIR-V ahead of time (`scripts/build-shaders.sh`; the `.spv` files are part of
//! the source tree and the local CI checks that they are what the sources compile to). A
//! kernel the driver refuses is [`EngineError::ShaderCompile`]. The kernels need no optional
//! device feature: weights and the KV pool are read as 32-bit words, and half floats are
//! converted in integer arithmetic.
//!
//! # Device memory
//!
//! Unlike Metal on Apple silicon, nothing here is shared with the host:
//!
//! - **Weights** are copied to device memory when the backend is built, one buffer per matrix.
//!   A matrix larger than the device lets a kernel address is refused then.
//! - **The KV pool** is device memory. Blocks enter and leave it through a staging buffer, by
//!   copy commands on the transfer queue, each with a fence ([`VulkanKvStore`] is the cache's
//!   tier-0 store over it; it has no host addresses, so the cache keeps tier 1 in host memory).
//! - **A batch** copies the token embeddings (looked up on the host) to the device, runs the
//!   kernels and copies the decode rows' logits back, all in one command buffer on the
//!   compute queue; the call returns when the device has finished it. The next token is
//!   chosen on the host, by the same code as the CPU backend (so a NaN is reported the same
//!   way).
//!
//! # Queues
//!
//! Batches go to a compute queue, of a family that does not also draw if the device has one.
//! Block copies go to a transfer queue: a transfer-only family if there is one
//! ([`TransferQueue::Dedicated`]), otherwise another queue ([`TransferQueue::Separate`]),
//! otherwise the compute queue ([`TransferQueue::Shared`], with a warning in the log).
//!
//! # Not yet done
//!
//! As on Metal, the matrix-product kernels use one invocation per output element and decode
//! the weight row for every token of a prefill batch, and they read weights a byte at a time.
//! The norm and attention kernels are one invocation per token, or per head and token, with
//! plain loops. Correct, not fast.
//!
//! No device with a transfer-only queue has run this code: the choice of queues is tested on
//! the queue families such devices report, and the copies themselves on devices where they
//! share a queue or have a second general one.

mod gpu;
mod pool;

pub use gpu::TransferQueue;
pub use pool::VulkanKvStore;

use crate::batch::check_batch;
use crate::dequant::dequantize_row;
use crate::kv::{KvDtype, KvLayout};
use crate::model::{Matrix, ModelWeights, RopePairing};
use crate::rope::rope_table;
use crate::{BackendOptions, BufferHandle, ComputeBackend, FenceId, argmax};
use ash::vk;
use engine_core::{EngineError, Result};
use engine_proto::{ExecutionBatch, ExecutionResult};
use engine_weights::Dtype;
use gpu::{Buf, Core, Gpu, Kernel, Pass, Place, Which, fault};
use pool::PoolShared;
use std::sync::Arc;
use std::time::Instant;

const NAME: &str = "vulkan";

/// Bytes of weights copied to the device per copy command.
const UPLOAD_CHUNK: usize = 16 << 20;

// The push-constant blocks of the kernels; the shaders declare the same fields in the same
// order. All fields are 32 bits, so the structs have no padding.

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    hidden: u32,
    src_first: u32,
    dst_first: u32,
    has_delta: u32,
    weight_offset: u32,
    eps: f32,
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
    slot_words: u32,
    key_base: u32,
    value_base: u32,
    token_words: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    block_tokens: u32,
    f16: u32,
    tokens: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KvStoreParams {
    slot_words: u32,
    key_base: u32,
    value_base: u32,
    token_words: u32,
    kv_dim: u32,
    block_tokens: u32,
    f16: u32,
    tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluParams {
    width: u32,
    tokens: u32,
}

const _: () = assert!(size_of::<NormParams>() == 24);
const _: () = assert!(size_of::<RopeParams>() == 16);
const _: () = assert!(size_of::<GemvParams>() == 24);
const _: () = assert!(size_of::<AttnParams>() == 44);
const _: () = assert!(size_of::<KvStoreParams>() == 32);
const _: () = assert!(size_of::<SwigluParams>() == 8);

/// Kernel calls of one layer (14, and one to spare), and of the logits after the last.
const CALLS_PER_LAYER: u32 = 15;
const CALLS_AFTER_LAYERS: u32 = 2;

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
                "the Vulkan backend has no kernel for weight format {other}"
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
    /// Token embeddings, written by the host and copied to `x` at the start of a batch.
    embed_host: Buf,
    /// The residual stream: one row of `hidden` per token.
    x: Buf,
    /// Normalised input of the current sub-layer.
    n: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    /// Attention output before the output projection.
    attn: Buf,
    /// Output of a projection back into the residual stream.
    proj: Buf,
    gate: Buf,
    up: Buf,
    /// Logits of the last batch's decode rows: one row of `vocab` each.
    logits: Buf,
    /// `logits`, copied back at the end of a batch for the host to read.
    logits_host: Buf,
    positions: Buf,
    slot_mapping: Buf,
    /// Per token: where its row's block table starts in `block_tables`.
    table_offsets: Buf,
    block_tables: Buf,
    rope: Buf,
    /// Norm weights and biases, as `f32`.
    vectors: Buf,
}

pub struct VulkanBackend {
    // Everything made from the device holds the device, so the order of these fields does not
    // matter for dropping.
    gpu: Gpu,
    bufs: Buffers,
    /// The weight matrices on the device, by their offset in the model file, ascending.
    matrices: Vec<(usize, Buf)>,
    pool: Option<Arc<PoolShared>>,
    weights: Arc<ModelWeights>,
    opts: BackendOptions,
    layout: KvLayout,
    layer_vectors: Vec<LayerVectors>,
    final_norm: u32,
    /// Entries `block_tables` has room for.
    table_capacity: usize,
    /// Rows of the last batch, and how many of the last were decode rows.
    last_rows: usize,
    last_decode: usize,
    /// Set when the driver ends an invocation's loops early: the rounds it gives, and the
    /// longest context the attention kernel computes within them. See [`LoopLimit`].
    loop_limit: Option<LoopLimit>,
}

/// What a driver that ends loops early allows (see `shaders/vulkan/loop_selftest.comp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LoopLimit {
    /// Loop rounds one invocation gets, over all its loops together.
    rounds: u32,
    /// The longest context, in tokens, whose attention fits in them.
    context: u32,
}

/// Loop rounds one invocation of the attention kernel makes for a token that attends over
/// `context` tokens. Per position: the key product twice and the value sum once, each
/// `head_dim` rounds and the round that ends the loop, and one round of each of the two outer
/// loops. Then the loop that clears the output, the one that scales it, and the rounds that
/// end the two outer loops.
///
/// Measured on Mesa 22.3's llvmpipe, which gives 65,535 rounds: with a head of 16 elements
/// every context up to 1,235 tokens was right and every one from 1,236 wrong, which is where
/// this count passes 65,535.
fn attention_loop_rounds(context: u64, head_dim: u64) -> u64 {
    context * (3 * (head_dim + 1) + 2) + 2 * (head_dim + 1) + 2
}

impl LoopLimit {
    /// What `rounds` allow a model whose heads have `head_dim` elements: the longest context
    /// whose attention needs fewer rounds than the device gives.
    fn new(rounds: u32, head_dim: u32) -> LoopLimit {
        let (budget, head_dim) = (u64::from(rounds), u64::from(head_dim));
        let fixed = attention_loop_rounds(0, head_dim);
        let each = attention_loop_rounds(1, head_dim) - fixed;
        let context = budget.saturating_sub(fixed + 1) / each;
        LoopLimit {
            rounds,
            context: u32::try_from(context).unwrap_or(u32::MAX),
        }
    }

    /// An error if a token of `batch` attends over more tokens than the device can loop over.
    /// Computing it anyway would give a wrong result and no sign of it.
    fn check(&self, batch: &ExecutionBatch, device: &str) -> Result<()> {
        let longest = batch
            .positions
            .iter()
            .copied()
            .max()
            .map_or(0, |last| u64::from(last) + 1);
        if longest > u64::from(self.context) {
            return Err(fault(format!(
                "a context of {longest} tokens: the driver of `{device}` ends a kernel's loops \
                 after {} rounds, which is enough for a context of {} tokens with this model. \
                 The result would be wrong, so the batch is refused",
                self.rounds, self.context
            )));
        }
        Ok(())
    }
}

impl VulkanBackend {
    /// A backend for `weights` on this machine's best Vulkan device: a discrete GPU before an
    /// integrated one, before a software implementation (which is logged as a warning).
    ///
    /// The Vulkan loader is found the way the system finds libraries, or at the path in the
    /// environment variable `VORTEX_VULKAN_LOADER` if it is set.
    pub fn new(weights: Arc<ModelWeights>, opts: BackendOptions) -> Result<VulkanBackend> {
        let cfg = weights.config();
        opts.validate(cfg.max_position_embeddings)?;
        let layout = KvLayout::for_model(cfg, opts.block_tokens, opts.kv_dtype)?;
        for m in weights.matrices() {
            gemv_kernel(m.dtype)?;
        }
        let core = Core::open()?;
        let calls = cfg.num_layers * CALLS_PER_LAYER + CALLS_AFTER_LAYERS;
        let gpu = Gpu::new(core.clone(), calls)?;
        let loop_limit = match gpu.loop_budget()? {
            None => None,
            Some(rounds) => {
                // The other kernels loop over one row of a matrix or one token's activations:
                // at most two rounds an element, and a few for the blocks of a row.
                let widest = weights.matrices().map(|m| m.cols).max().unwrap_or(0);
                let widest = widest.max(cfg.hidden_size as usize) as u64;
                if 2 * widest + 64 >= u64::from(rounds) {
                    return Err(fault(format!(
                        "the driver of `{}` ends a kernel's loops after {rounds} rounds; this \
                         model's rows of {widest} elements need more",
                        core.name()
                    )));
                }
                let limit = LoopLimit::new(rounds, cfg.head_dim());
                tracing::warn!(
                    device = core.name(),
                    rounds,
                    longest_context = limit.context,
                    "the Vulkan driver ends a kernel's loops early: contexts longer than \
                     {} tokens are refused, not computed wrongly",
                    limit.context
                );
                Some(limit)
            }
        };

        // The matrices the kernels multiply by: every one but the embedding table, which the
        // host looks tokens up in (unless it is also the output projection).
        let embed = weights.embed();
        let mut wanted: Vec<&Matrix> = weights
            .matrices()
            .filter(|m| *m != embed || embed == weights.output())
            .collect();
        wanted.sort_by_key(|m| m.offset);
        wanted.dedup_by_key(|m| m.offset);
        let largest = wanted.iter().map(|m| m.len_bytes()).max().unwrap_or(0);
        let staging = core.alloc(
            largest.min(UPLOAD_CHUNK),
            Place::Staging,
            false,
            "weights staging",
        )?;
        let mut matrices = Vec::with_capacity(wanted.len());
        for m in wanted {
            let bytes = weights.matrix_bytes(m);
            let buf = core.alloc(bytes.len(), Place::Device, false, "weights")?;
            for (i, chunk) in bytes.chunks(UPLOAD_CHUNK).enumerate() {
                // SAFETY: the staging buffer is at least `chunk.len()` bytes, and the copy
                // that last read it was waited for.
                unsafe {
                    std::ptr::copy_nonoverlapping(chunk.as_ptr(), staging.ptr(), chunk.len());
                }
                let region = [vk::BufferCopy::default()
                    .dst_offset((i * UPLOAD_CHUNK) as u64)
                    .size(chunk.len() as u64)];
                core.one_shot(Which::Transfer, |cmd| {
                    // SAFETY: `cmd` is recording; the region is inside both buffers.
                    unsafe {
                        core.device
                            .cmd_copy_buffer(cmd, staging.raw, buf.raw, &region)
                    };
                })?;
            }
            matrices.push((m.offset, buf));
        }
        drop(staging);

        let hidden = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let kv_dim = layout.token_elems();
        let t = opts.max_batch_tokens;
        let rows = opts.max_batch_rows;
        let table_capacity = rows * opts.max_context.div_ceil(opts.block_tokens as usize);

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

        let device = |count: usize, what| core.alloc(count * 4, Place::Device, true, what);
        let shared = |count: usize, what| core.alloc(count * 4, Place::Shared, true, what);
        let filled = |values: &[f32], what| -> Result<Buf> {
            let buf = core.alloc(values.len() * 4, Place::Shared, false, what)?;
            // SAFETY: a new buffer nothing else refers to; nothing runs on the device.
            unsafe { buf.view_mut::<f32>(values.len()) }.copy_from_slice(values);
            Ok(buf)
        };
        let vocab = cfg.vocab_size as usize;
        let bufs = Buffers {
            embed_host: core.alloc(t * hidden * 4, Place::Staging, true, "embeddings")?,
            x: device(t * hidden, "activations")?,
            n: device(t * hidden, "activations")?,
            q: device(t * hidden, "activations")?,
            k: device(t * kv_dim, "activations")?,
            v: device(t * kv_dim, "activations")?,
            attn: device(t * hidden, "activations")?,
            proj: device(t * hidden, "activations")?,
            gate: device(t * inter, "activations")?,
            up: device(t * inter, "activations")?,
            logits: device(rows * vocab, "logits")?,
            logits_host: core.alloc(rows * vocab * 4, Place::Staging, true, "logits")?,
            positions: shared(t, "batch indices")?,
            slot_mapping: shared(t, "batch indices")?,
            table_offsets: shared(t, "batch indices")?,
            block_tables: shared(table_capacity, "block tables")?,
            rope: filled(&rope, "rotary table")?,
            vectors: filled(&vectors, "norm weights and biases")?,
        };
        Ok(VulkanBackend {
            gpu,
            bufs,
            matrices,
            pool: None,
            weights,
            opts,
            layout,
            layer_vectors,
            final_norm,
            table_capacity,
            last_rows: 0,
            last_decode: 0,
            loop_limit,
        })
    }

    /// The longest context this device computes, if its driver sets one below the options'
    /// `max_context`: some drivers end a kernel's loops after a fixed number of rounds (Mesa
    /// 22's llvmpipe does), and a longer context would come out wrong. Batches beyond it are
    /// refused with an error.
    pub fn context_limit(&self) -> Option<u32> {
        self.loop_limit
            .map(|limit| limit.context)
            .filter(|&context| (context as usize) < self.opts.max_context)
    }

    /// The device's name, as its driver reports it.
    pub fn device_name(&self) -> &str {
        self.gpu.core.name()
    }

    /// Whether the device is a software implementation of Vulkan, running on the CPU.
    pub fn is_software(&self) -> bool {
        self.gpu.core.is_software()
    }

    /// Which queue copies KV blocks.
    pub fn transfer_queue(&self) -> TransferQueue {
        self.gpu.core.plan.transfer
    }

    pub fn kv_layout(&self) -> &KvLayout {
        &self.layout
    }

    pub fn options(&self) -> &BackendOptions {
        &self.opts
    }

    /// The tier-0 store to give `engine_kv::KvCache`, once the pool exists.
    pub fn kv_store(&self) -> Option<VulkanKvStore> {
        self.pool
            .as_ref()
            .map(|pool| VulkanKvStore { pool: pool.clone() })
    }

    fn pool(&self) -> Result<&Arc<PoolShared>> {
        self.pool
            .as_ref()
            .ok_or_else(|| fault("the KV pool has not been allocated".to_owned()))
    }

    fn matrix(&self, m: &Matrix) -> Result<&Buf> {
        self.matrices
            .binary_search_by_key(&m.offset, |(offset, _)| *offset)
            .map(|i| &self.matrices[i].1)
            .map_err(|_| {
                fault(format!(
                    "the matrix at offset {} is not on the device",
                    m.offset
                ))
            })
    }

    /// Records `y[t] = m . x[t] (+ bias)` for `tokens` tokens.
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
            &[self.matrix(m)?, x, y, &self.bufs.vectors],
            [m.rows, tokens, 1],
        )
    }

    /// Records the whole forward pass of a checked batch whose host-side inputs are in place.
    fn encode(&self, pass: &Pass<'_>, batch: &ExecutionBatch, pool: &PoolShared) -> Result<()> {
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
        // The pool is addressed in 32-bit words: every offset in a block is a multiple of 4
        // bytes (an even number of half floats per token, or floats).
        let slot_words = (pool.slot_bytes() / 4) as u32;
        let token_words = (layout.token_bytes() / 4) as u32;

        pass.copy(&b.embed_host, &b.x, t * hidden as usize * 4);
        let norm = |first: usize, count: usize, has_delta: bool, weight: u32| {
            let params = NormParams {
                hidden,
                src_first: first as u32,
                dst_first: 0,
                has_delta: u32::from(has_delta),
                weight_offset: weight,
                eps: cfg.rms_norm_eps,
            };
            pass.run(
                Kernel::Norm,
                &params,
                &[&b.x, &b.proj, &b.n, &b.vectors],
                [count, 1, 1],
            )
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
                &[values, &b.rope, &b.positions],
                [head_dim as usize / 2, heads as usize, t],
            )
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
            norm(0, t, l > 0, lv.attn_norm)?;
            self.gemv(pass, &lw.q, &b.n, &b.q, lv.q_bias, t)?;
            self.gemv(pass, &lw.k, &b.n, &b.k, lv.k_bias, t)?;
            self.gemv(pass, &lw.v, &b.n, &b.v, lv.v_bias, t)?;
            rope(&b.q, heads)?;
            rope(&b.k, kv_heads)?;

            let (key_base, value_base) = (
                (layout.key_offset(l, 0) / 4) as u32,
                (layout.value_offset(l, 0) / 4) as u32,
            );
            let store = KvStoreParams {
                slot_words,
                key_base,
                value_base,
                token_words,
                kv_dim: kv_dim as u32,
                block_tokens: layout.block_tokens,
                f16,
                tokens: t as u32,
            };
            pass.run(
                Kernel::KvStore,
                &store,
                &[&b.k, &b.v, &pool.buf, &b.slot_mapping],
                [token_words as usize, t, 1],
            )?;
            let attention = AttnParams {
                slot_words,
                key_base,
                value_base,
                token_words,
                heads,
                kv_heads,
                head_dim,
                block_tokens: layout.block_tokens,
                f16,
                tokens: t as u32,
                scale: 1.0 / (head_dim as f32).sqrt(),
            };
            pass.run(
                Kernel::Attention,
                &attention,
                &[
                    &b.q,
                    &b.attn,
                    &pool.buf,
                    &b.positions,
                    &b.table_offsets,
                    &b.block_tables,
                ],
                [heads as usize, t, 1],
            )?;

            self.gemv(pass, &lw.o, &b.attn, &b.proj, lv.o_bias, t)?;
            norm(0, t, true, lv.ffn_norm)?;
            self.gemv(pass, &lw.gate, &b.n, &b.gate, None, t)?;
            self.gemv(pass, &lw.up, &b.n, &b.up, None, t)?;
            let swiglu = SwigluParams {
                width: cfg.intermediate_size,
                tokens: t as u32,
            };
            pass.run(
                Kernel::Swiglu,
                &swiglu,
                &[&b.gate, &b.up],
                [cfg.intermediate_size as usize, t, 1],
            )?;
            self.gemv(pass, &lw.down, &b.gate, &b.proj, None, t)?;
        }

        // Logits, for decode rows: their tokens are the batch's last ones, one per row. The
        // norm adds the last layer's feed-forward output for those tokens (the others' keys
        // and values are already in the pool, which is all a prefill token is for).
        let decode = batch.num_decode_seqs as usize;
        if decode > 0 {
            norm(t - decode, decode, true, self.final_norm)?;
            self.gemv(pass, self.weights.output(), &b.n, &b.logits, None, decode)?;
            pass.copy(
                &b.logits,
                &b.logits_host,
                decode * cfg.vocab_size as usize * 4,
            );
        }
        Ok(())
    }
}

impl ComputeBackend for VulkanBackend {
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
        self.pool = Some(Arc::new(PoolShared::new(
            &self.gpu.core,
            slots,
            block_bytes,
        )?));
        Ok(BufferHandle(0))
    }

    /// The block is copied into a staging buffer before this returns, so `src_ram` is not
    /// read afterwards; the copy to the device runs on the transfer queue.
    unsafe fn copy_kv_block_async(
        &self,
        src_ram: *const u8,
        dst_slot: u32,
        len: usize,
    ) -> Result<FenceId> {
        // SAFETY: the caller guarantees `src_ram` for at least the duration of the call.
        unsafe { self.pool()?.upload(src_ram, dst_slot, len) }.map(FenceId)
    }

    /// The block arrives in `dst_ram` when [`poll_fence`](ComputeBackend::poll_fence) returns
    /// true for the fence, not before.
    unsafe fn read_kv_block_async(
        &self,
        src_slot: u32,
        dst_ram: *mut u8,
        len: usize,
    ) -> Result<FenceId> {
        // SAFETY: the caller guarantees `dst_ram` until the fence is reported signalled.
        unsafe { self.pool()?.download(src_slot, dst_ram, len) }.map(FenceId)
    }

    fn poll_fence(&self, fence: FenceId) -> bool {
        match &self.pool {
            Some(pool) => pool.poll(fence.0),
            None => true,
        }
    }

    fn copy_kv_slot(&mut self, src: u32, dst: u32) -> Result<()> {
        self.pool()?.copy(src, dst)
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
        let cfg = self.weights.config();
        check_batch(batch, &self.opts, cfg.vocab_size, pool.slots())?;
        if let Some(limit) = &self.loop_limit {
            limit.check(batch, self.gpu.core.name())?;
        }
        if batch.block_tables.len() > self.table_capacity {
            return Err(EngineError::Protocol(format!(
                "execution batch: block tables of {} entries, the backend was built for {}",
                batch.block_tables.len(),
                self.table_capacity
            )));
        }

        // The batch's index arrays and the token embeddings, written where the device reads.
        let t = batch.num_tokens();
        let hidden = cfg.hidden_size as usize;
        let b = &self.bufs;
        // SAFETY: all five views: nothing runs on the device, since the previous batch was
        // waited for, and each buffer has exactly one view, alive only inside this block.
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
            let x = b.embed_host.view_mut::<f32>(t * hidden);
            let embed = self.weights.embed();
            for (i, &id) in batch.token_ids.iter().enumerate() {
                dequantize_row(
                    embed.dtype,
                    self.weights.row_bytes(embed, id as usize),
                    &mut x[i * hidden..(i + 1) * hidden],
                )?;
            }
        }

        let pass = self.gpu.pass()?;
        self.encode(&pass, batch, pool)?;
        pass.finish()?;

        let decode = batch.num_decode_seqs as usize;
        let rows = batch.num_rows();
        let vocab = cfg.vocab_size as usize;
        // SAFETY: the pass has finished, and nothing else views the logits.
        let logits = unsafe { self.bufs.logits_host.view::<f32>(decode * vocab) };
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
        // SAFETY: nothing runs on the device outside `execute_batch_into`, which needs
        // `&mut self`.
        let all = unsafe { self.bufs.logits_host.view::<f32>(self.last_decode * vocab) };
        Some(&all[d * vocab..(d + 1) * vocab])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers Mesa 22.3's llvmpipe showed: 65,535 rounds, heads of 16 elements, every
    /// context up to 1,235 tokens right and 1,236 the first wrong one.
    #[test]
    fn the_context_limit_is_where_llvmpipe_went_wrong() {
        assert!(attention_loop_rounds(1235, 16) < 65_535);
        assert!(attention_loop_rounds(1236, 16) > 65_535);
        let limit = LoopLimit::new(65_535, 16);
        assert_eq!((limit.rounds, limit.context), (65_535, 1235));
        // Wider heads cost more rounds a position: a real model gets a few hundred tokens.
        assert_eq!(LoopLimit::new(65_535, 64).context, 331);
        assert!(attention_loop_rounds(331, 64) < 65_535);
        assert!(attention_loop_rounds(332, 64) >= 65_535);
        // A budget too small for anything allows no context at all.
        assert_eq!(LoopLimit::new(30, 16).context, 0);
        assert_eq!(LoopLimit::new(0, 16).context, 0);
    }

    #[test]
    fn a_batch_beyond_the_limit_is_refused_and_one_at_it_is_not() {
        let limit = LoopLimit::new(65_535, 16);
        let mut batch = ExecutionBatch::with_capacity(8, 2, 8);
        // Positions count from 0: position 1,234 attends over 1,235 tokens.
        batch.positions.extend([7, 1234, 3]);
        limit.check(&batch, "a device").unwrap();
        batch.positions.push(1235);
        let err = limit.check(&batch, "a device").unwrap_err().to_string();
        assert!(
            err.contains("a context of 1236 tokens")
                && err.contains("65535 rounds")
                && err.contains("1235 tokens")
                && err.contains("`a device`"),
            "{err}"
        );
        batch.positions.clear();
        limit.check(&batch, "a device").unwrap();
    }
}
