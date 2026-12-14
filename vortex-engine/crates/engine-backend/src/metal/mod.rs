//! The Metal backend, for Apple-silicon GPUs.
//!
//! The forward pass is the CPU reference's ([`crate::cpu`]), step for step, with each step a
//! kernel from `shaders/metal`:
//!
//! | step | kernel |
//! | :--- | :--- |
//! | residual add and RMS norm | `fused_rmsnorm_residual` |
//! | every matrix product, from the stored weight format | `fused_dequant_gemv_<format>` for up to 24 tokens, `fused_dequant_gemm_<format>` for more |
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
//! # The same result whatever else is in the batch
//!
//! A token's logits depend on its own sequence and not, in any bit, on the other rows of the
//! batch or on how many there are. So every kernel takes its sums in an order that the token
//! alone decides:
//!
//! - Attention cuts a token's context into segments of `SEGMENT` positions, one threadgroup
//!   each, so that one decode token over a long context keeps the GPU busy; a second kernel
//!   adds the segments up in order, one threadgroup a head. The partial results live in a buffer made once, and a
//!   batch whose segments do not all fit it is computed some tokens at a time.
//! - The norm adds a token's squares in an order the hidden size and the device decide.
//! - The two families of matrix kernels (one for a few tokens, one for many) sum a row in the
//!   same order, a chunk of 64 columns at a time with fused multiply-adds, so it does not
//!   matter which of them a batch's size picks.
//!
//! # Weights at any alignment
//!
//! The weight decoders read four bytes at a time through a type with no alignment, so that an
//! unaligned tensor is not a special case. A block's scale is a half float, which they convert
//! with the GPU's own instruction; the kernels are not used on a GPU whose conversion differs
//! from the exact one for any of the 65,536 halves (checked when they are compiled).

mod gpu;

use crate::batch::{check_batch, check_slot};
use crate::dequant::dequantize_row;
use crate::kv::{HostKvStore, KvDtype, KvLayout, SharedPool};
use crate::model::{
    Connect, FeedForward, Head, Matrix, Mixer, ModelWeights, MoeBlock, Residual, RopePairing,
    SwiGluBlock,
};
use crate::rope::{imrope_text_table, rope_table};
use crate::segments::{PARTIAL_SLOTS_PER_TOKEN, SEGMENT, attention_call};
use crate::{BackendOptions, BufferHandle, ComputeBackend, FenceId, argmax};
use engine_core::{EngineError, Result};
use engine_proto::{ExecutionBatch, ExecutionResult};
use engine_weights::Dtype;
use gpu::{Buf, Gpu, Grid, Kernel, Pass, TILE_THREADS, fault};
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Instant;

const NAME: &str = "metal";

/// The tile of `fused_dequant_gemm`: rows by tokens (`GEMM_ROWS`, `GEMM_TOKENS` in the shader).
const GEMM_ROWS: usize = 64;
const GEMM_TOKENS: usize = 32;

/// The most tokens the small-batch kernels are used for; a larger batch goes to
/// `fused_dequant_gemm`. Measured on an M4 Max with Qwen2.5-0.5B: a batch's matrix products
/// take 2.3 ms for one token and 0.7 ms more for each further one with the small-batch
/// kernels, and 22 ms for anything up to a tile's 32 tokens with the tile kernels.
const GEMV_TOKENS: usize = 24;

/// Chunk sums a threadgroup of the small-batch kernels has room for (`GEMV_PARTS` in the
/// shader), and the columns of a chunk (`CHUNK`).
const GEMV_PARTS: usize = 4096;
const CHUNK: usize = 64;

/// The most threads in a threadgroup of the small-batch kernels.
const GEMV_THREADS: usize = 1024;

/// The threadgroup of a small-batch kernel for a matrix of `cols` columns, where a SIMD group
/// is `width` threads and a threadgroup at most `most_threads`: its rows and its threads.
/// `(0, 0)`: a row is too long for the kernel.
///
/// A unit of the kernel's work is one row by one chunk of columns. A thread takes the units
/// `thread, thread + threads, ...`, and the threads of a SIMD group run in step, so the rows
/// are chosen for one unit a thread with the fewest threads left without one, and never more
/// chunk sums than the kernel has room for.
fn gemv_shape(cols: usize, width: usize, most_threads: usize) -> (usize, usize) {
    let chunks = cols.div_ceil(CHUNK).max(1);
    let most_threads = (most_threads.min(GEMV_THREADS) / width).max(1) * width;
    // (units, threads, rows) of the best so far: the largest share of threads with a unit,
    // then the fewest rows.
    let mut best: Option<(usize, usize, usize)> = None;
    for rows in 1..=GEMV_PARTS / chunks {
        let units = rows * chunks;
        let threads = units.div_ceil(width) * width;
        if threads > most_threads {
            break;
        }
        if best.is_none_or(|(u, t, _)| units * t > u * threads) {
            best = Some((units, threads, rows));
        }
    }
    match best {
        Some((_, threads, rows)) => (rows, threads),
        // More chunks than a threadgroup has threads: the threads take turns at one row.
        None if chunks <= GEMV_PARTS => (1, most_threads),
        None => (0, 0),
    }
}

/// SIMD groups in a threadgroup of the norm kernel, at most (`NORM_GROUPS` in the shader).
const NORM_GROUPS: usize = 32;

/// The threadgroup of the norm kernel for `hidden` elements, where a SIMD group is `width`
/// threads and a threadgroup at most `most_threads`: its SIMD groups, as many as give every
/// thread one element where the device allows it, and never more than one SIMD group can
/// reduce the sums of.
fn norm_groups_for(hidden: usize, width: usize, most_threads: usize) -> usize {
    hidden
        .div_ceil(width)
        .min(most_threads / width)
        .min(width)
        .clamp(1, NORM_GROUPS)
}

// The parameter structs of the kernels; the shaders declare the same fields in the same order.

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    hidden: u32,
    src_first: u32,
    dst_first: u32,
    has_delta: u32,
    threads: u32,
    weight_offset: u32,
    eps: f32,
    groups: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopeParams {
    heads: u32,
    head_dim: u32,
    half_split: u32,
    tokens: u32,
    rope_dims: u32,
    _pad: [u32; 3],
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
    group_rows: u32,
    threads: u32,
    /// The small-batch kernels only: with `indirect`, output row `t` uses the matrix at
    /// `weight_offset + picks[t] * expert_stride` and input row `t / x_div`.
    expert_stride: u64,
    x_div: u32,
    indirect: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeParams {
    experts: u32,
    k: u32,
    tokens: u32,
    hidden: u32,
    normalize: u32,
    scale: f32,
    has_shared: u32,
    shared_gate_offset: u32,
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
    first_token: u32,
    segs: u32,
    combine_threads: u32,
    combine_width: u32,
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
const _: () = assert!(size_of::<RopeParams>() == 32);
const _: () = assert!(size_of::<GemvParams>() == 56);
const _: () = assert!(size_of::<MoeParams>() == 32);
const _: () = assert!(size_of::<AttnParams>() == 80);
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
        Dtype::Q5_K => Kernel::GemvQ5K,
        Dtype::Q6_K => Kernel::GemvQ6K,
        other => {
            return Err(EngineError::Unsupported(format!(
                "the Metal backend has no kernel for weight format {other}"
            )));
        }
    })
}

/// The tile kernel of the format `dtype`.
fn gemm_kernel(dtype: Dtype) -> Result<Kernel> {
    Ok(match gemv_kernel(dtype)? {
        Kernel::GemvF32 => Kernel::GemmF32,
        Kernel::GemvF16 => Kernel::GemmF16,
        Kernel::GemvBf16 => Kernel::GemmBf16,
        Kernel::GemvQ4_0 => Kernel::GemmQ4_0,
        Kernel::GemvQ5_0 => Kernel::GemmQ5_0,
        Kernel::GemvQ8_0 => Kernel::GemmQ8_0,
        Kernel::GemvQ4K => Kernel::GemmQ4K,
        Kernel::GemvQ5K => Kernel::GemmQ5K,
        Kernel::GemvQ6K => Kernel::GemmQ6K,
        other => return Err(fault(format!("{other:?} is not a matrix kernel"))),
    })
}

/// Where each layer's vectors are in the vectors buffer, in floats, block by block.
struct LayerVectors {
    mixer_in: ConnectVectors,
    mixer: MixerVectors,
    ffn_in: ConnectVectors,
    ffn: FfnVectors,
}

enum ConnectVectors {
    Norm(u32),
}

enum MixerVectors {
    Attention {
        q_bias: Option<u32>,
        k_bias: Option<u32>,
        v_bias: Option<u32>,
        o_bias: Option<u32>,
        /// Per-head norm weights of the queries and keys, if the block has them.
        q_norm: Option<u32>,
        k_norm: Option<u32>,
    },
}

enum FfnVectors {
    SwiGlu,
    /// A mixture of experts: the bytes from one expert's matrix to the next's in each of the
    /// three 3-D tensors, and where the shared expert's gate is, if there is one.
    Moe {
        strides: [u64; 3],
        shared_gate: Option<u32>,
    },
}

/// The bytes from one expert's `pick` matrix to the next's, if every expert's is the same
/// shape and format and the experts follow each other at one stride in one file: the slices
/// of one 3-D tensor, which the indirect matrix kernel reads in place.
fn expert_stride(m: &MoeBlock, pick: impl Fn(&SwiGluBlock) -> &Matrix) -> Result<u64> {
    let first = pick(&m.experts[0]);
    let stride = match m.experts.get(1) {
        Some(e) => pick(e).offset.checked_sub(first.offset),
        None => Some(0),
    };
    let even = stride.is_some_and(|stride| {
        m.experts.iter().enumerate().all(|(i, e)| {
            let x = pick(e);
            (x.dtype, x.rows, x.cols, x.row_bytes, x.part)
                == (
                    first.dtype,
                    first.rows,
                    first.cols,
                    first.row_bytes,
                    first.part,
                )
                && x.offset == first.offset + i * stride
        })
    });
    match stride {
        Some(stride) if even => Ok(stride as u64),
        _ => Err(EngineError::Unsupported(
            "experts that are not the slices of one tensor, which the Metal kernels read the \
             experts from"
                .to_owned(),
        )),
    }
}

/// The buffers of the forward pass, all made when the backend is built.
struct Buffers {
    /// The residual stream: one row of `hidden` per token.
    x: Buf,
    /// Normalised input of the current sub-layer.
    n: Buf,
    /// Queries: one row of `q_dim` per token.
    q: Buf,
    k: Buf,
    v: Buf,
    /// Gated attention: the query projection's output, `[q_h | gate_h]` per head (two rows of
    /// `q_dim` per token), and the gates split out of it.
    packed: Buf,
    attn_gate: Buf,
    /// Attention output before the output projection: one row of `q_dim` per token.
    attn: Buf,
    /// The segments' partial attention results: per (token, head, segment), the largest
    /// score, the sum of the weights and the weighted values (`head_dim + 2` floats).
    partial: Buf,
    /// Output of a projection back into the residual stream.
    proj: Buf,
    gate: Buf,
    up: Buf,
    /// A mixture of experts: the router's probabilities (a row of `experts` per token), each
    /// token's `k` picks and their weights, the chosen experts' work (a row per pick), the
    /// shared expert's gate (one per token) and output.
    probs: Buf,
    picks: Buf,
    pick_weights: Buf,
    expert_gate: Buf,
    expert_up: Buf,
    expert_out: Buf,
    shared_gates: Buf,
    shared_out: Buf,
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
    /// The most threads a threadgroup of the small-batch matrix kernels is given.
    gemv_threads: usize,
    /// Threads in a threadgroup of the kernel that combines attention segments: one for
    /// every dimension of a head, in whole SIMD groups.
    combine_threads: usize,
    /// Rows of the last batch, and how many of the last were decode rows.
    last_rows: usize,
    last_decode: usize,
}

impl MetalBackend {
    /// A backend for `weights` on the system's GPU.
    pub fn new(weights: Arc<ModelWeights>, opts: BackendOptions) -> Result<MetalBackend> {
        MetalBackend::with_small_threadgroups(weights, opts, GEMV_THREADS)
    }

    /// As [`MetalBackend::new`], with the threadgroups of the small-batch matrix kernels held
    /// to `most_threads` threads (in whole SIMD groups, and at least one). For tests: a row
    /// with more chunks of columns than a threadgroup has threads is computed by the threads
    /// in turns, and at 1,024 threads no real model has such a row.
    #[doc(hidden)]
    pub fn with_small_threadgroups(
        weights: Arc<ModelWeights>,
        opts: BackendOptions,
        most_threads: usize,
    ) -> Result<MetalBackend> {
        let cfg = weights.config();
        if let Some(what) = weights.metal_refusal() {
            return Err(EngineError::Unsupported(format!(
                "the model has {what}, which only the CPU backend runs so far; the Metal \
                 kernels for it are stage 7 of docs/MODEL_SUPPORT_PLAN.md"
            )));
        }
        opts.validate(cfg.max_position_embeddings)?;
        let layout = KvLayout::for_model(cfg, opts.block_tokens, opts.kv_dtype)?;
        for m in weights.matrices() {
            gemm_kernel(m.dtype)?;
            if gemv_shape(m.cols, 32, GEMV_THREADS).0 == 0 {
                return Err(EngineError::Unsupported(format!(
                    "a weight matrix of {} columns; the Metal matrix kernels are built for up \
                     to {}",
                    m.cols,
                    GEMV_PARTS * CHUNK
                )));
            }
        }
        let gpu = Gpu::new()?;
        for m in weights.matrices() {
            let most = gpu.max_group(gemm_kernel(m.dtype)?);
            if most < TILE_THREADS {
                return Err(EngineError::Unsupported(format!(
                    "`{}` runs threadgroups of at most {most} threads; the Metal matrix \
                     kernels are written for {TILE_THREADS}",
                    gpu.name()
                )));
            }
        }
        let combine_width = gpu.width(Kernel::AttentionCombine);
        let combine_threads = (cfg.head_dim() as usize).div_ceil(combine_width) * combine_width;
        if combine_threads > gpu.max_group(Kernel::AttentionCombine) {
            return Err(EngineError::Unsupported(format!(
                "attention heads of {} dimensions; `{}` runs threadgroups of at most {} \
                 threads, and the Metal attention kernels give every dimension one",
                cfg.head_dim(),
                gpu.name(),
                gpu.max_group(Kernel::AttentionCombine)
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
        // The widest dense feed-forward: the model's, or a shared expert's.
        let inter = weights
            .layers()
            .iter()
            .filter_map(|l| match &l.ffn {
                FeedForward::Moe(m) => m.shared.as_ref().map(|s| s.ffn.gate.rows),
                FeedForward::SwiGlu(_) => None,
            })
            .fold(cfg.intermediate_size as usize, usize::max);
        // Mixtures of experts: picks per token, experts, and an expert's width (0, 0, 0 without).
        let (moe_k, moe_experts, moe_inter) = cfg.moe.as_ref().map_or((0, 0, 0), |m| {
            (
                m.experts_per_token as usize,
                m.num_experts as usize,
                m.expert_intermediate_size as usize,
            )
        });
        let kv_dim = layout.token_elems();
        let t = opts.max_batch_tokens;
        let rows = opts.max_batch_rows;
        let table_capacity = rows * opts.max_context.div_ceil(opts.block_tokens as usize);
        let partial_slots =
            (t * PARTIAL_SLOTS_PER_TOKEN).max(opts.max_context.div_ceil(SEGMENT as usize));
        let heads = cfg.num_attention_heads as usize;

        let mut vectors: Vec<f32> = Vec::new();
        let mut put = |v: &[f32]| -> Result<u32> {
            let at = u32::try_from(vectors.len())
                .map_err(|_| fault("the model's vectors do not fit a 32-bit offset".into()))?;
            vectors.extend_from_slice(v);
            Ok(at)
        };
        let mut layer_vectors = Vec::with_capacity(weights.layers().len());
        for layer in weights.layers() {
            let bias = |put: &mut dyn FnMut(&[f32]) -> Result<u32>, b: &Option<Vec<f32>>| {
                b.as_deref().map(put).transpose()
            };
            // The two norms first, then the biases: the order the buffer has always had.
            let mixer_in = match &layer.mixer_in {
                Connect::Norm(w) => ConnectVectors::Norm(put(w)?),
                // Refused above (`cpu_only`); named again here, never reached.
                Connect::Hyper(_) => {
                    return Err(EngineError::Unsupported(format!(
                        "{}, which the Metal backend does not run yet",
                        weights.cpu_only().unwrap_or("this model")
                    )));
                }
            };
            let ffn_in = match &layer.ffn_in {
                Connect::Norm(w) => ConnectVectors::Norm(put(w)?),
                // Refused above (`cpu_only`); named again here, never reached.
                Connect::Hyper(_) => {
                    return Err(EngineError::Unsupported(format!(
                        "{}, which the Metal backend does not run yet",
                        weights.cpu_only().unwrap_or("this model")
                    )));
                }
            };
            let mixer = match &layer.mixer {
                Mixer::Attention(a) => {
                    if a.output_gate && a.q_bias.is_some() {
                        // The CPU adds it to the queries after the split; no recipe has one.
                        return Err(EngineError::Unsupported(
                            "gated attention with a query bias".to_owned(),
                        ));
                    }
                    MixerVectors::Attention {
                        q_bias: bias(&mut put, &a.q_bias)?,
                        k_bias: bias(&mut put, &a.k_bias)?,
                        v_bias: bias(&mut put, &a.v_bias)?,
                        o_bias: bias(&mut put, &a.o_bias)?,
                        q_norm: bias(&mut put, &a.q_norm)?,
                        k_norm: bias(&mut put, &a.k_norm)?,
                    }
                }
                Mixer::DeltaNet(_) => {
                    return Err(EngineError::Unsupported(format!(
                        "{}, which the Metal backend does not run yet",
                        weights.metal_refusal().unwrap_or("this model")
                    )));
                }
            };
            let ffn = match &layer.ffn {
                FeedForward::SwiGlu(_) => FfnVectors::SwiGlu,
                FeedForward::Moe(m) => FfnVectors::Moe {
                    strides: [
                        expert_stride(m, |e| &e.gate)?,
                        expert_stride(m, |e| &e.up)?,
                        expert_stride(m, |e| &e.down)?,
                    ],
                    shared_gate: m.shared.as_ref().map(|s| put(&s.gate)).transpose()?,
                },
            };
            layer_vectors.push(LayerVectors {
                mixer_in,
                mixer,
                ffn_in,
                ffn,
            });
        }
        let final_norm = match weights.head() {
            Head::Norm(w) => put(w)?,
            Head::Hyper(_) => {
                return Err(EngineError::Unsupported(format!(
                    "{}, which the Metal backend does not run yet",
                    weights.cpu_only().unwrap_or("this model")
                )));
            }
        };
        // The CPU's table: `rope_dims` floats a position, the head dimension except for Qwen4,
        // which turns part of each head with IMRoPE (a plain rotation for text).
        let rope = match &cfg.qwen4 {
            Some(q) => imrope_text_table(
                q.attention.rope_theta,
                q.attention.rope_dims as usize,
                q.attention.rope_sections,
                opts.max_context,
            )?,
            None => rope_table(cfg.rope_theta, cfg.head_dim() as usize, opts.max_context),
        };
        let q_dim = cfg.q_dim() as usize;
        let gated = weights
            .layers()
            .iter()
            .any(|l| matches!(&l.mixer, Mixer::Attention(a) if a.output_gate));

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
            q: floats(t * q_dim)?,
            k: floats(t * kv_dim)?,
            v: floats(t * kv_dim)?,
            packed: floats(if gated { t * 2 * q_dim } else { 1 })?,
            attn_gate: floats(if gated { t * q_dim } else { 1 })?,
            attn: floats(t * q_dim)?,
            partial: floats(partial_slots * heads * (cfg.head_dim() as usize + 2))?,
            proj: floats(t * hidden)?,
            gate: floats(t * inter)?,
            up: floats(t * inter)?,
            probs: floats((t * moe_experts).max(1))?,
            picks: gpu.alloc((t * moe_k).max(1) * 4)?,
            pick_weights: floats((t * moe_k).max(1))?,
            expert_gate: floats((t * moe_k * moe_inter).max(1))?,
            expert_up: floats((t * moe_k * moe_inter).max(1))?,
            expert_out: floats((t * moe_k * hidden).max(1))?,
            shared_gates: floats(if moe_k > 0 { t } else { 1 })?,
            shared_out: floats(if moe_k > 0 { t * hidden } else { 1 })?,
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
            gemv_threads: most_threads,
            combine_threads,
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
        let few = tokens <= GEMV_TOKENS;
        let kernel = if few {
            gemv_kernel(m.dtype)?
        } else {
            gemm_kernel(m.dtype)?
        };
        let (group_rows, threads) = if few {
            gemv_shape(
                m.cols,
                self.gpu.width(kernel),
                self.gpu.max_group(kernel).min(self.gemv_threads),
            )
        } else {
            (GEMM_ROWS, TILE_THREADS)
        };
        let params = GemvParams {
            weight_offset: m.offset as u64,
            rows: m.rows as u32,
            cols: m.cols as u32,
            row_bytes: m.row_bytes as u32,
            tokens: tokens as u32,
            has_bias: u32::from(bias.is_some()),
            bias_offset: bias.unwrap_or(0),
            group_rows: group_rows as u32,
            threads: threads as u32,
            expert_stride: 0,
            x_div: 1,
            indirect: 0,
        };
        let grid = if few {
            Grid::Sized(threads, m.rows.div_ceil(group_rows), tokens, 1)
        } else {
            Grid::Sized(
                TILE_THREADS,
                m.rows.div_ceil(GEMM_ROWS),
                tokens.div_ceil(GEMM_TOKENS),
                1,
            )
        };
        pass.run(
            kernel,
            &params,
            &[
                (&self.weights_buf, 0),
                (x, 0),
                (y, 0),
                (&self.bufs.vectors, 0),
                // The small-batch kernels' expert picks, not read by a plain call.
                (&self.bufs.picks, 0),
            ],
            grid,
        );
        Ok(())
    }

    /// Encodes `y[r] = E[picks[r]] . x[r / x_div]` for `rows` rows: each row a token's chosen
    /// expert, where `m` is expert 0's matrix and the experts follow it at `stride` bytes.
    /// Always the small-batch kernels, whose sums for one row are those of a plain call.
    #[allow(clippy::too_many_arguments)]
    fn gemv_experts(
        &self,
        pass: &Pass<'_>,
        m: &Matrix,
        stride: u64,
        x: &Buf,
        y: &Buf,
        rows: usize,
        x_div: usize,
    ) -> Result<()> {
        let kernel = gemv_kernel(m.dtype)?;
        let (group_rows, threads) = gemv_shape(
            m.cols,
            self.gpu.width(kernel),
            self.gpu.max_group(kernel).min(self.gemv_threads),
        );
        let params = GemvParams {
            weight_offset: m.offset as u64,
            rows: m.rows as u32,
            cols: m.cols as u32,
            row_bytes: m.row_bytes as u32,
            tokens: rows as u32,
            has_bias: 0,
            bias_offset: 0,
            group_rows: group_rows as u32,
            threads: threads as u32,
            expert_stride: stride,
            x_div: x_div as u32,
            indirect: 1,
        };
        pass.run(
            kernel,
            &params,
            &[
                (&self.weights_buf, 0),
                (x, 0),
                (y, 0),
                (&self.bufs.vectors, 0),
                (&self.bufs.picks, 0),
            ],
            Grid::Sized(threads, m.rows.div_ceil(group_rows), rows, 1),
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

        let norm_width = self.gpu.width(Kernel::Norm);
        let norm_groups = norm_groups_for(
            hidden as usize,
            norm_width,
            self.gpu.max_group(Kernel::Norm),
        );
        let norm = |first: usize, count: usize, to: usize, has_delta: bool, weight: u32| {
            let params = NormParams {
                hidden,
                src_first: first as u32,
                dst_first: to as u32,
                has_delta: u32::from(has_delta),
                threads: (norm_groups * norm_width) as u32,
                weight_offset: weight,
                eps: cfg.rms_norm_eps,
                groups: norm_groups as u32,
            };
            pass.run(
                Kernel::Norm,
                &params,
                &[(&b.x, 0), (&b.proj, 0), (&b.n, 0), (&b.vectors, 0)],
                Grid::Sized(norm_groups * norm_width, count, 1, 1),
            );
        };
        // Rotates the first `rope_dims` dimensions of each head: by the model's pairing when
        // that is the whole head, else by the half-split one, as the CPU's `rotate_partial`.
        let rope = |values: &Buf, heads: u32, rope_dims: u32| {
            let params = RopeParams {
                heads,
                head_dim,
                half_split: if rope_dims == head_dim { half_split } else { 1 },
                tokens: t as u32,
                rope_dims,
                _pad: [0; 3],
            };
            pass.run(
                Kernel::Rope,
                &params,
                &[(values, 0), (&b.rope, 0), (&b.positions, 0)],
                Grid::Threads(rope_dims as usize / 2, heads as usize, t),
            );
        };
        // An RMS norm of every head of every token, in place: the norm kernel with a head as its
        // row.
        let head_groups = norm_groups_for(
            head_dim as usize,
            norm_width,
            self.gpu.max_group(Kernel::Norm),
        );
        let head_norm = |values: &Buf, heads: u32, weight: u32| {
            let params = NormParams {
                hidden: head_dim,
                src_first: 0,
                dst_first: 0,
                has_delta: 0,
                threads: (head_groups * norm_width) as u32,
                weight_offset: weight,
                eps: cfg.rms_norm_eps,
                groups: head_groups as u32,
            };
            pass.run(
                Kernel::Norm,
                &params,
                &[(values, 0), (values, 0), (values, 0), (&b.vectors, 0)],
                Grid::Sized(head_groups * norm_width, t * heads as usize, 1, 1),
            );
        };
        let q_dim = cfg.q_dim();

        // One residual stream: a block leaves its output in `proj`, and the next norm (the
        // next block's connection, or the final norm) adds it to `x` before normalising. The
        // first block has nothing to add.
        match self.weights.residual() {
            Residual::Single => {}
            Residual::Hyper { .. } => {
                return Err(EngineError::Unsupported(
                    "hyper-connections, which the Metal backend does not run yet".to_owned(),
                ));
            }
        }
        let mut pending = false;
        for (layer, lv) in self.weights.layers().iter().zip(&self.layer_vectors) {
            match &lv.mixer_in {
                ConnectVectors::Norm(w) => norm(0, t, 0, pending, *w),
            }
            match (&layer.mixer, &lv.mixer) {
                (Mixer::DeltaNet(_), _) => {
                    return Err(EngineError::Unsupported(
                        "gated delta-net layers, which the Metal backend does not run yet"
                            .to_owned(),
                    ));
                }
                (
                    Mixer::Attention(lw),
                    MixerVectors::Attention {
                        q_bias,
                        k_bias,
                        v_bias,
                        o_bias,
                        q_norm,
                        k_norm,
                    },
                ) => {
                    let l = lw.kv_layer as usize;
                    if lw.output_gate {
                        self.gemv(pass, &lw.q, &b.n, &b.packed, *q_bias, t)?;
                        pass.run(
                            Kernel::SplitQueryGate,
                            &[q_dim, head_dim],
                            &[(&b.packed, 0), (&b.q, 0), (&b.attn_gate, 0)],
                            Grid::Threads(q_dim as usize, t, 1),
                        );
                    } else {
                        self.gemv(pass, &lw.q, &b.n, &b.q, *q_bias, t)?;
                    }
                    self.gemv(pass, &lw.k, &b.n, &b.k, *k_bias, t)?;
                    self.gemv(pass, &lw.v, &b.n, &b.v, *v_bias, t)?;
                    if let Some(w) = q_norm {
                        head_norm(&b.q, heads, *w);
                    }
                    if let Some(w) = k_norm {
                        head_norm(&b.k, kv_heads, *w);
                    }
                    rope(&b.q, heads, lw.rope_dims as u32);
                    rope(&b.k, kv_heads, lw.rope_dims as u32);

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
                    // As many tokens a call as the partial buffer holds the segments of.
                    let mut first = 0;
                    while first < t {
                        let (count, segs) =
                            attention_call(&batch.positions[first..t], self.partial_slots);
                        if count == 0 {
                            return Err(fault(format!(
                                "position {} has more segments than the {} the attention buffer holds",
                                batch.positions[first], self.partial_slots
                            )));
                        }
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
                            tokens: count as u32,
                            scale: lw.scale,
                            first_token: first as u32,
                            segs,
                            combine_threads: self.combine_threads as u32,
                            combine_width: self.gpu.width(Kernel::AttentionCombine) as u32,
                            _pad: 0,
                        };
                        pass.run(
                            Kernel::Attention,
                            &attention,
                            &[
                                (&b.q, 0),
                                (&b.partial, 0),
                                (pool_buf, 0),
                                (&b.positions, 0),
                                (&b.table_offsets, 0),
                                (&b.block_tables, 0),
                            ],
                            Grid::Groups(segs as usize, heads as usize, count),
                        );
                        pass.run(
                            Kernel::AttentionCombine,
                            &attention,
                            &[(&b.partial, 0), (&b.attn, 0), (&b.positions, 0)],
                            Grid::Sized(self.combine_threads, heads as usize, count, 1),
                        );
                        first += count;
                    }

                    if lw.output_gate {
                        let count = t as u32 * q_dim;
                        pass.run(
                            Kernel::OutputGate,
                            &count,
                            &[(&b.attn, 0), (&b.attn_gate, 0)],
                            Grid::Threads(count as usize, 1, 1),
                        );
                    }
                    self.gemv(pass, &lw.o, &b.attn, &b.proj, *o_bias, t)?;
                }
            }
            pending = true;
            match &lv.ffn_in {
                ConnectVectors::Norm(w) => norm(0, t, 0, pending, *w),
            }
            match (&layer.ffn, &lv.ffn) {
                (
                    FeedForward::Moe(m),
                    FfnVectors::Moe {
                        strides,
                        shared_gate,
                    },
                ) => {
                    let k = m.experts_per_token;
                    let params = MoeParams {
                        experts: m.experts.len() as u32,
                        k: k as u32,
                        tokens: t as u32,
                        hidden,
                        normalize: u32::from(m.normalize_weights),
                        scale: m.weights_scale,
                        has_shared: u32::from(m.shared.is_some()),
                        shared_gate_offset: shared_gate.unwrap_or(0),
                    };
                    self.gemv(pass, &m.router, &b.n, &b.probs, None, t)?;
                    pass.run(
                        Kernel::MoeRoute,
                        &params,
                        &[(&b.probs, 0), (&b.picks, 0), (&b.pick_weights, 0)],
                        Grid::Threads(t, 1, 1),
                    );
                    let e0 = &m.experts[0];
                    let rows = t * k;
                    self.gemv_experts(pass, &e0.gate, strides[0], &b.n, &b.expert_gate, rows, k)?;
                    self.gemv_experts(pass, &e0.up, strides[1], &b.n, &b.expert_up, rows, k)?;
                    let count = (rows * e0.gate.rows) as u32;
                    pass.run(
                        Kernel::Swiglu,
                        &count,
                        &[(&b.expert_gate, 0), (&b.expert_up, 0)],
                        Grid::Threads(count as usize, 1, 1),
                    );
                    self.gemv_experts(
                        pass,
                        &e0.down,
                        strides[2],
                        &b.expert_gate,
                        &b.expert_out,
                        rows,
                        1,
                    )?;
                    if let Some(shared) = &m.shared {
                        let f = &shared.ffn;
                        self.gemv(pass, &f.gate, &b.n, &b.gate, None, t)?;
                        self.gemv(pass, &f.up, &b.n, &b.up, None, t)?;
                        let count = (t * f.gate.rows) as u32;
                        pass.run(
                            Kernel::Swiglu,
                            &count,
                            &[(&b.gate, 0), (&b.up, 0)],
                            Grid::Threads(count as usize, 1, 1),
                        );
                        self.gemv(pass, &f.down, &b.gate, &b.shared_out, None, t)?;
                        pass.run(
                            Kernel::MoeSharedGate,
                            &params,
                            &[(&b.n, 0), (&b.vectors, 0), (&b.shared_gates, 0)],
                            Grid::Threads(t, 1, 1),
                        );
                    }
                    pass.run(
                        Kernel::MoeCombine,
                        &params,
                        &[
                            (&b.expert_out, 0),
                            (&b.pick_weights, 0),
                            (&b.shared_out, 0),
                            (&b.shared_gates, 0),
                            (&b.proj, 0),
                        ],
                        Grid::Threads(hidden as usize, t, 1),
                    );
                }
                (FeedForward::Moe(_), _) | (FeedForward::SwiGlu(_), FfnVectors::Moe { .. }) => {
                    return Err(fault(
                        "a layer's feed-forward does not match its vectors".into(),
                    ));
                }
                (FeedForward::SwiGlu(lw), FfnVectors::SwiGlu) => {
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
            }
            pending = true;
        }

        // Logits, for decode rows: their tokens are the batch's last ones, one per row. The
        // norm adds the last layer's feed-forward output for those tokens (the others' keys
        // and values are already in the pool, which is all a prefill token is for).
        let decode = batch.num_decode_seqs as usize;
        if decode > 0 {
            norm(t - decode, decode, 0, pending, self.final_norm);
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
    fn the_norm_kernel_is_given_a_thread_an_element_where_it_can_be() {
        // 896 elements are 28 SIMD groups of 32; 64 are two; 16 are part of one.
        assert_eq!(norm_groups_for(896, 32, 1024), 28);
        assert_eq!(norm_groups_for(64, 32, 1024), 2);
        assert_eq!(norm_groups_for(16, 32, 1024), 1);
        // No more SIMD groups than the device's threadgroups hold, than the kernel has room
        // for, or than one SIMD group has threads to reduce the sums of.
        assert_eq!(norm_groups_for(896, 32, 256), 8);
        assert_eq!(norm_groups_for(4096, 32, 1024), 32);
        assert_eq!(norm_groups_for(8192, 64, 4096), NORM_GROUPS);
        assert_eq!(norm_groups_for(4096, 16, 1024), 16);
    }

    #[test]
    fn a_group_of_the_small_batch_kernels_is_a_unit_a_thread() {
        // 896 columns are 14 chunks: 16 rows make 224 units, seven SIMD groups with a unit a
        // thread.
        assert_eq!(gemv_shape(896, 32, 1024), (16, 224));
        // 4,864 columns are 76 chunks: 8 rows make 608 units, nineteen SIMD groups.
        assert_eq!(gemv_shape(4864, 32, 1024), (8, 608));
        // On a GPU with smaller threadgroups: 2 rows fill 152 of 160 threads, 5 rows 380 of
        // 384.
        assert_eq!(gemv_shape(4864, 32, 256), (2, 160));
        assert_eq!(gemv_shape(4864, 32, 512), (5, 384));
        // A short row: one chunk, and 32 rows are a SIMD group.
        assert_eq!(gemv_shape(64, 32, 1024), (32, 32));
        assert_eq!(gemv_shape(33, 32, 1024), (32, 32));
        // More chunks than threads: one row, whose chunks the threads take in turns; and the
        // longest row the chunk sums have room for, and the first that is too long.
        assert_eq!(gemv_shape(1025 * CHUNK, 32, 1024), (1, 1024));
        assert_eq!(gemv_shape(GEMV_PARTS * CHUNK, 32, 1024), (1, 1024));
        assert_eq!(gemv_shape(GEMV_PARTS * CHUNK + 1, 32, 1024), (0, 0));
        for cols in (1..=GEMV_PARTS * CHUNK).step_by(7) {
            for most in [32usize, 256, 1024] {
                let (rows, threads) = gemv_shape(cols, 32, most);
                assert!(rows >= 1, "{cols} columns");
                assert!(
                    rows * cols.div_ceil(CHUNK) <= GEMV_PARTS,
                    "{cols} columns: {rows} rows"
                );
                assert!(
                    (32..=most).contains(&threads) && threads % 32 == 0,
                    "{cols} columns: {threads} threads"
                );
            }
        }
    }
}
