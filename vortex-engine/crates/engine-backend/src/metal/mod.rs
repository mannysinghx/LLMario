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
//! GPU has finished it. Its calls run in the order encoded, except inside a concurrent section
//! (the MoE block): there, calls between two barriers (a level) may run together. Every call
//! of a section is checked when it is encoded against the others of its level, from the
//! buffers each kernel writes; a clash is an error, never a race.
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
//! # The same result whatever else is in the batch (default mode)
//!
//! The optional grouped expert kernels use SIMD-group matrix accumulation
//! for large K-quant batches. Switching between those and GEMV can change
//! rounding. The optional SIMD prefill kernels also change rounding. See [`MetalBackend::set_grouped_experts`].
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

use crate::advice::{Advisor, RowAdviceStats, Table};
use crate::batch::{check_batch, check_slot};
use crate::dequant::dequantize_row;
use crate::kv::{HostKvStore, KvDtype, KvLayout, SharedPool};
use crate::model::{
    Connect, DeltaNetBlock, FeedForward, Head, HyperMix, IndexerBlock, Inject, Matrix, Mixer,
    ModelWeights, MoeBlock, Pair, PleBlock, Residual, RopePairing, SwiGluBlock,
};
use crate::rope::{imrope_text_table, rope_table};
use crate::segments::{PARTIAL_SLOTS_PER_TOKEN, SEGMENT, attention_call};
use crate::state_slots::SlotBook;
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

/// Chunk sums a threadgroup of the small-batch kernels may hold (the threadgroup memory a call
/// sets for them, `gemv_shared_bytes`), and the columns of a chunk (`CHUNK` in the shaders).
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

/// Bytes of threadgroup memory a small-batch matrix call of `group_rows` rows of `cols` columns
/// uses: a float for each (row, chunk of the row), rounded up to the 16 bytes Metal sets lengths
/// in. At most `GEMV_PARTS` floats, which `gemv_shape` keeps to.
fn gemv_shared_bytes(group_rows: usize, cols: usize) -> usize {
    (group_rows * cols.div_ceil(CHUNK) * 4).next_multiple_of(16)
}

/// Matrices this close in a file share a GPU buffer: the bytes between them (norm vectors and
/// the like, which the backend copies at start) are not worth a buffer boundary. A table read
/// on the host, or a layer that is never run, is far larger.
const SPAN_GAP: usize = 1 << 20;

/// The ranges of the model's files to share with the GPU: `(file, start, end)` for each run of
/// `ranges` (`(file, start, end)` of every matrix a kernel reads) no more than `gap` apart,
/// widened to whole pages and no further than `mapped(file)`, the bytes mapped for that file.
///
/// macOS reads in and wires the whole of a buffer that wraps a mapped file as soon as a kernel
/// reads any of it (stage 8 part A, `gpu.rs`'s `residency_of_a_bound_file_buffer`), so the
/// bytes no kernel reads must lie outside every buffer.
fn weight_spans(
    mut ranges: Vec<(u32, usize, usize)>,
    page: usize,
    gap: usize,
    mapped: impl Fn(u32) -> usize,
) -> Vec<(u32, usize, usize)> {
    ranges.sort_unstable();
    let mut spans: Vec<(u32, usize, usize)> = Vec::new();
    for (part, start, end) in ranges {
        let (start, end) = (start / page * page, end.div_ceil(page) * page);
        let end = end.min(mapped(part));
        match spans.last_mut() {
            Some(last) if last.0 == part && start <= last.2.saturating_add(gap) => {
                last.2 = last.2.max(end);
            }
            _ => spans.push((part, start, end)),
        }
    }
    spans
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
    /// Rows of weights, used in turn (row `r` takes row `r % weight_rows`): 1, or Qwen4's
    /// streams.
    weight_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HcParams {
    hidden: u32,
    streams: u32,
    tokens: u32,
    width: u32,
    rank: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DeltaParams {
    k_heads: u32,
    v_heads: u32,
    head_dim: u32,
    taps: u32,
    channels: u32,
    tokens: u32,
    slot_len: u32,
    layer_base: u32,
    conv_len: u32,
    conv_offset: u32,
    dt_offset: u32,
    a_offset: u32,
    norm_offset: u32,
    eps: f32,
    groups: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PleParams {
    hidden: u32,
    streams: u32,
    tokens: u32,
    taps: u32,
    dilation: u32,
    slot_len: u32,
    hist_base: u32,
    conv_offset: u32,
    groups: u32,
    threads: u32,
    _pad: [u32; 2],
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
    /// Expert kernels: with `indirect`, output row `t` uses the matrix at
    /// `weight_offset + picks[t] * expert_stride` and input row `t / x_div`.
    expert_stride: u64,
    x_div: u32,
    indirect: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SplitQ8Params {
    weight_offset: u64,
    cols: u32,
    row_bytes: u32,
    tokens: u32,
    first: u32,
    second: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<SplitQ8Params>() == 32);

/// Whether `moe_route` can route among `experts`: a lane of its SIMD group (of `width`) holds
/// every `width`-th expert and marks the ones taken in a 64-bit mask.
fn route_fits(experts: usize, width: usize) -> Result<()> {
    if experts > 64 * width {
        return Err(EngineError::Unsupported(format!(
            "a mixture of {experts} experts; the Metal routing kernel handles at most {} \
             (64 for each of a SIMD group's {width} threads)",
            64 * width
        )));
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FusedParams {
    gate_offset: u64,
    up_offset: u64,
    gate_stride: u64,
    up_stride: u64,
    rows: u32,
    cols: u32,
    row_bytes: u32,
    tokens: u32,
    x_div: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<FusedParams>() == 56);

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupParams {
    experts: u32,
    k: u32,
    tokens: u32,
    tile_width: u32,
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
    /// 1: each token attends to the positions its indexer chose (`cells` and `lens`).
    sparse: u32,
    cap: u32,
    token_major: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IndexParams {
    slot_bytes: u64,
    raw_base: u64,
    pool_base: u64,
    key_bytes: u32,
    dim: u32,
    heads: u32,
    pool: u32,
    best: u32,
    block_tokens: u32,
    f16: u32,
    tokens: u32,
    rope_dims: u32,
    cap: u32,
    max_groups: u32,
    threads: u32,
    eps: f32,
    scale: f32,
    k_norm_offset: u32,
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

const _: () = assert!(size_of::<NormParams>() == 36);
const _: () = assert!(size_of::<HcParams>() == 32);
const _: () = assert!(size_of::<DeltaParams>() == 64);
const _: () = assert!(size_of::<PleParams>() == 48);
const _: () = assert!(size_of::<RopeParams>() == 32);
const _: () = assert!(size_of::<GemvParams>() == 56);
const _: () = assert!(size_of::<MoeParams>() == 32);
const _: () = assert!(size_of::<AttnParams>() == 88);
const _: () = assert!(size_of::<IndexParams>() == 88);
const _: () = assert!(size_of::<KvStoreParams>() == 48);

fn paired_gate_kernel(dtype: Dtype) -> Option<Kernel> {
    match dtype {
        Dtype::Q4_K => Some(Kernel::PairedQ4K),
        Dtype::Q5_K => Some(Kernel::PairedQ5K),
        _ => None,
    }
}

fn fused_kernel(dtype: Dtype) -> Option<Kernel> {
    match dtype {
        Dtype::Q4_K => Some(Kernel::FusedQ4K),
        Dtype::Q5_K => Some(Kernel::FusedQ5K),
        Dtype::Q6_K => Some(Kernel::FusedQ6K),
        _ => None,
    }
}

fn grouped_kernel(dtype: Dtype, adaptive: bool) -> Option<Kernel> {
    if adaptive {
        return match dtype {
            Dtype::Q4_K => Some(Kernel::AdaptiveQ4K),
            Dtype::Q5_K => Some(Kernel::AdaptiveQ5K),
            Dtype::Q6_K => Some(Kernel::AdaptiveQ6K),
            _ => None,
        };
    }
    match dtype {
        Dtype::Q4_K => Some(Kernel::GroupedQ4K),
        Dtype::Q5_K => Some(Kernel::GroupedQ5K),
        Dtype::Q6_K => Some(Kernel::GroupedQ6K),
        _ => None,
    }
}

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

// A 260x8192 projection at 511 tokens has only 40 wide groups.
// The smaller tile provides 144 groups without splitting the reduction.
fn narrow_projection(rows: usize, cols: usize, tokens: usize) -> bool {
    rows <= 320 && cols >= 4096 && tokens >= 64
}

// Qwen4 combined QKV/gate and SSM output. The latter shape is
// also used by the attention output. Both have complete 32-row tiles.
fn large_projection(rows: usize, cols: usize, tokens: usize) -> bool {
    tokens >= 64 && matches!((rows, cols), (12288, 2048) | (2048, 4096))
}

fn projection_grid(kernel: Kernel, rows: usize, tokens: usize) -> Grid {
    let (threads, features, batch) = match kernel {
        Kernel::NarrowQ8 => (128, 32, 32),
        Kernel::LargeQ8 | Kernel::SplitQ8 => (128, 32, 64),
        Kernel::WideQ8 => (256, 64, 64),
        _ => (TILE_THREADS, GEMM_ROWS, GEMM_TOKENS),
    };
    Grid::Sized(threads, rows.div_ceil(features), tokens.div_ceil(batch), 1)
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
    ple: Option<PleVectors>,
    mixer_in: ConnectVectors,
    mixer: MixerVectors,
    ffn_in: ConnectVectors,
    ffn: FfnVectors,
}

/// Where a connection's weights are in the vectors buffer: an RMS norm's, or a
/// hyper-connection mix's norms (a row per stream).
#[derive(Clone, Copy)]
enum ConnectVectors {
    Norm(u32),
    Hyper(u32),
}

/// The n-gram embeddings' norms (a row per stream each) and convolution taps.
struct PleVectors {
    norm_key: u32,
    norm_query: u32,
    norm_conv: u32,
    conv: u32,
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
        /// The indexer's query and key norm weights, if the block has one.
        index: Option<(u32, u32)>,
    },
    /// The delta net's convolution taps, `dt_bias`, `A` and output norm.
    DeltaNet {
        conv: u32,
        dt_bias: u32,
        a: u32,
        norm: u32,
    },
}

/// Qwen4's sizes, for its buffers and kernels.
#[derive(Clone, Copy)]
struct Qwen4Dims {
    streams: usize,
    k_heads: usize,
    v_heads: usize,
    /// Width of the delta net's heads, and the side of each head's state.
    ssm_dim: usize,
    conv_kernel: usize,
    /// The convolution's channels: queries, keys and values.
    channels: usize,
    /// Floats of one delta-net layer's state in a slot: convolution, then the heads' states.
    layer_len: usize,
    conv_len: usize,
    /// Floats of one slot.
    slot_len: usize,
    /// Floats from a slot's start to the n-gram embeddings' convolution history.
    ple_hist_base: usize,
    /// The n-gram embeddings' heads, their width and the n-gram size (0, 0, 0 without).
    ple_heads: usize,
    ple_head_dim: usize,
    ngram: usize,
}

impl Qwen4Dims {
    fn new(q: &engine_core::qwen4::Qwen4Config) -> Qwen4Dims {
        let d = &q.delta_net;
        let (k_heads, v_heads, ssm_dim) = (
            d.num_k_heads as usize,
            d.num_v_heads as usize,
            d.head_dim as usize,
        );
        let conv_kernel = d.conv_kernel as usize;
        let channels = (2 * k_heads + v_heads) * ssm_dim;
        let conv_len = (conv_kernel - 1) * channels;
        let layer_len = conv_len + v_heads * ssm_dim * ssm_dim;
        let streams = q.hc_streams as usize;
        let delta_layers = q.trunk_mixers().0 as usize;
        let ple_hist_base = delta_layers * layer_len;
        let (ple_heads, ple_head_dim, ngram, ple_len) = match &q.ple {
            Some(p) => {
                let ngram = p.ngram_size as usize;
                let history = (p.conv_kernel as usize - 1) * ngram;
                (
                    p.num_heads() as usize,
                    p.head_dim as usize,
                    ngram,
                    history * streams * q.hidden_size as usize,
                )
            }
            None => (0, 0, 0, 0),
        };
        Qwen4Dims {
            streams,
            k_heads,
            v_heads,
            ssm_dim,
            conv_kernel,
            channels,
            layer_len,
            conv_len,
            slot_len: ple_hist_base + ple_len,
            ple_hist_base,
            ple_heads,
            ple_head_dim,
            ngram,
        }
    }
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
    /// The residual stream: one row of `hidden` per token, or with hyper-connections one per
    /// stream of each token.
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
    expert_map: Buf,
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
    // Qwen4 (one float each for any other model).
    /// A hyper-connection mix: the streams normalised, the `down` product, a separate inject
    /// product, the low-rank values, the injects (a row of `streams` per token), and the gate.
    xn: Buf,
    down: Buf,
    inject_raw: Buf,
    lo: Buf,
    inject: Buf,
    hc_gate: Buf,
    /// The delta net: a joined product, the convolution's input, `z`, `beta`, `alpha`, the
    /// convolution's output and the heads' output.
    joined: Buf,
    qkv: Buf,
    z: Buf,
    beta: Buf,
    alpha: Buf,
    conv_out: Buf,
    dn_out: Buf,
    /// Every state slot (`slot_len` floats each), and each token's slot.
    state: Buf,
    token_slot: Buf,
    /// The n-gram embeddings: the gathered rows, the key, the value, the normalised streams,
    /// `value * gate` and its norm.
    emb: Buf,
    ple_key: Buf,
    ple_value: Buf,
    ple_query: Buf,
    gated: Buf,
    normalized: Buf,
    /// Sparse attention (one float each without it): the indexer's queries and keys, a pooled
    /// key being made, each token's group scores and choices, its chosen positions and their
    /// count, and two counters (choices made, and those a tie decided).
    idx_q: Buf,
    idx_k: Buf,
    idx_scratch: Buf,
    scores: Buf,
    chosen: Buf,
    cells: Buf,
    lens: Buf,
    counters: Buf,
}

/// One kernel's share of the GPU time, from the profile mode
/// ([`MetalBackend::set_profile`]).
#[derive(Debug, Clone, PartialEq)]
pub struct KernelTime {
    /// The kernel's name in `shaders/metal`.
    pub kernel: &'static str,
    pub calls: u64,
    /// GPU seconds, from each call's command buffer: the kernel and the start of a command
    /// buffer, which is small but not nothing.
    pub seconds: f64,
}

pub struct MetalBackend {
    // The buffers that wrap memory owned further down are declared, and so dropped, first.
    residency: Option<gpu::WeightResidency>,
    pool_buf: Option<Buf>,
    /// The ranges of the model's files that hold matrices the kernels read, each shared as it
    /// is mapped: `(file, start, end, buffer)`. Tables read on the host, and layers never run,
    /// are outside them, so macOS never wires them (see [`weight_spans`]).
    weights_bufs: Vec<(u32, usize, usize, Buf)>,
    bufs: Buffers,
    gpu: Gpu,
    grouped: bool,
    simd_delta: bool,
    delta_rows: bool,
    simd_q8: bool,
    wide_q8: bool,
    narrow_q8: bool,
    large_q8: bool,
    split_q8: bool,
    token_major_attention: bool,
    adaptive: bool,
    fused: bool,
    paired_gate: bool,
    pool: Option<SharedPool>,
    weights: Arc<ModelWeights>,
    opts: BackendOptions,
    layout: KvLayout,
    /// GPU seconds of every pass since the backend was built or the profile was last set.
    gpu_seconds: f64,
    host_timing: bool,
    layer_vectors: Vec<LayerVectors>,
    /// What the output projection reads: the final norm, or a hyper-connection mix.
    head_vectors: ConnectVectors,
    /// Qwen4's sizes, its state slots' bookkeeping, and each token's n-gram embedding rows.
    qwen4: Option<Qwen4Dims>,
    book: Option<SlotBook>,
    ple_rows: Vec<u32>,
    /// Hints each batch's embedding and n-gram rows to the OS before they are read.
    advice: Advisor,
    /// Whether the indexer chooses (a context past its budget), the entries of a token's row
    /// of chosen positions, and of its row of group scores.
    sparse: bool,
    index_cap: usize,
    max_groups: usize,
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
        Self::with_weight_residency(weights, opts, false)
    }

    /// Request early Metal residency for GPU weight spans on supported systems.
    /// The hint can increase memory pressure and is disabled by default.
    pub fn with_weight_residency(
        weights: Arc<ModelWeights>,
        opts: BackendOptions,
        enabled: bool,
    ) -> Result<Self> {
        Self::build(weights, opts, GEMV_THREADS, enabled)
    }

    /// Whether Metal accepted a residency set for this backend.
    pub fn weight_residency_requested(&self) -> bool {
        self.residency.is_some()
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
        Self::build(weights, opts, most_threads, false)
    }

    fn build(
        weights: Arc<ModelWeights>,
        opts: BackendOptions,
        most_threads: usize,
        resident: bool,
    ) -> Result<Self> {
        let cfg = weights.config();
        if let Some(what) = weights.metal_refusal() {
            return Err(EngineError::Unsupported(format!(
                "the model has {what}, which only the CPU backend runs so far; the Metal \
                 kernels for it are stage 7 of docs/MODEL_SUPPORT_PLAN.md"
            )));
        }
        opts.validate(cfg.max_position_embeddings)?;
        let layout = KvLayout::for_model(cfg, opts.block_tokens, opts.kv_dtype)?;
        let hyper = matches!(weights.residual(), Residual::Hyper { .. });
        for layer in weights.layers() {
            if [&layer.mixer_in, &layer.ffn_in]
                .iter()
                .any(|c| matches!(c, Connect::Hyper(_)) != hyper)
                || (layer.ple.is_some() && !hyper)
            {
                return Err(EngineError::Unsupported(
                    "a model that mixes hyper-connections with a single residual stream".to_owned(),
                ));
            }
        }
        // Up to the indexer's budget every position is chosen, in order: the dense attention
        // of the same weights, to the bit (tests/qwen4.rs), which is what runs. Past it, the
        // indexer's kernels choose (`sparse.metal`).
        let indexers = || {
            weights.layers().iter().filter_map(|l| match &l.mixer {
                Mixer::Attention(a) => a.indexer.as_ref(),
                Mixer::DeltaNet(_) | Mixer::Kimi(_) => None,
            })
        };
        let sparse = indexers().any(|x| opts.max_context / x.pool > x.top_k / x.pool);
        // Each token's chosen positions, at most; the groups it can see, at most; the widest
        // indexer query.
        let (index_cap, max_groups, index_q, index_dim) = if sparse {
            indexers().fold((1, 1, 1, 1), |(c, g, q, d), x| {
                (
                    c.max(opts.max_context.min(x.top_k + x.pool - 1)),
                    g.max(opts.max_context / x.pool),
                    q.max(x.heads * x.head_dim),
                    d.max(x.head_dim),
                )
            })
        } else {
            (1, 1, 1, 1)
        };
        if weights.layers().iter().filter(|l| l.ple.is_some()).count() > 1 {
            return Err(EngineError::Unsupported(
                "n-gram embeddings in more than one layer; the Metal backend gathers one \
                 layer's rows"
                    .to_owned(),
            ));
        }
        // Tables read on the host (`dequantize_row`, which decodes every format), not
        // multiplied: the token embeddings, unless the output projection is the same matrix,
        // and the n-gram embedding tables. The real Qwen4's are IQ4_NL, which Metal's matrix
        // kernels do not read.
        let tied = weights.output() == weights.embed();
        let host_table = |m: &Matrix| {
            (!tied && m == weights.embed())
                || weights
                    .layers()
                    .iter()
                    .filter_map(|l| l.ple.as_ref())
                    .any(|p| (p.table.part, p.table.offset) == (m.part, m.offset))
        };
        for m in weights.matrices().filter(|m| !host_table(m)) {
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
        for m in weights.matrices().filter(|m| !host_table(m)) {
            let most = gpu.max_group(gemm_kernel(m.dtype)?);
            if most < TILE_THREADS {
                return Err(EngineError::Unsupported(format!(
                    "`{}` runs threadgroups of at most {most} threads; the Metal matrix \
                     kernels are written for {TILE_THREADS}",
                    gpu.name()
                )));
            }
        }
        // The small-batch matrix kernels ask for up to GEMV_PARTS floats of threadgroup memory.
        let most_shared = gpu.max_shared(Kernel::GemvF32);
        if most_shared < GEMV_PARTS * 4 {
            return Err(EngineError::Unsupported(format!(
                "`{}` gives a threadgroup {most_shared} bytes of threadgroup memory; the Metal \
                 matrix kernels need up to {}",
                gpu.name(),
                GEMV_PARTS * 4
            )));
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
        // The ranges of the model's files that hold the matrices the kernels read, each
        // shared as it is mapped. A mapping covers whole pages, so a file's length rounded up
        // to a page is still mapped (the tail past the end of the file reads as zeros).
        let page = gpu.page_size();
        let ranges = weights
            .matrices()
            .filter(|m| !host_table(m))
            .map(|m| (m.part, m.offset, m.offset + m.len_bytes()))
            .collect();
        let mapped = |part: u32| weights.part_file_bytes(part).len().div_ceil(page) * page;
        let mut weights_bufs = Vec::new();
        for (part, start, end) in weight_spans(ranges, page, SPAN_GAP, mapped) {
            let file = weights.part_file_bytes(part);
            let base = NonNull::new(file.as_ptr().cast_mut())
                .and_then(|p| NonNull::new(p.as_ptr().wrapping_add(start)))
                .ok_or_else(|| fault(format!("file {part} of the model is not mapped")))?;
            // SAFETY: `weights` holds the mapping, which covers `start..end` (whole pages,
            // within the mapped length), and is dropped after `weights_bufs` (field order); no
            // kernel writes to these buffers.
            let buf = unsafe { gpu.wrap(base, end - start)? };
            weights_bufs.push((part, start, end, buf));
        }
        // Let Metal prepare the mapped weights while we build the remaining
        // buffers. Host-only embedding tables stay outside this request.
        let residency = if resident {
            gpu.request_weights(weights_bufs.iter().map(|(_, _, _, b)| b))
        } else {
            None
        };
        // An expert's matrices are read from the first expert's, at a stride: all of a layer's
        // must lie in one buffer.
        let span_of = |m: &Matrix| {
            weights_bufs.iter().position(|(part, start, end, _)| {
                *part == m.part && *start <= m.offset && m.offset + m.len_bytes() <= *end
            })
        };
        for layer in weights.layers() {
            if let FeedForward::Moe(moe) = &layer.ffn
                && let (Some(first), Some(last)) = (moe.experts.first(), moe.experts.last())
            {
                for (a, b) in first.matrices().zip(last.matrices()) {
                    if span_of(a).is_none() || span_of(a) != span_of(b) {
                        return Err(fault(
                            "a layer's experts are not in one range of the model file".into(),
                        ));
                    }
                }
            }
        }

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
        route_fits(moe_experts, gpu.width(Kernel::MoeRoute))?;
        let kv_dim = layout.token_elems();
        let t = opts.max_batch_tokens;
        let rows = opts.max_batch_rows;
        let book = SlotBook::for_model(&weights, &opts)?;
        let qwen4 = cfg.qwen4.as_ref().map(Qwen4Dims::new);
        let streams = qwen4.map_or(1, |q| q.streams);
        let wide = streams * hidden;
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
            let mut connect = |c: &Connect| -> Result<ConnectVectors> {
                Ok(match c {
                    Connect::Norm(w) => ConnectVectors::Norm(put(w)?),
                    Connect::Hyper(h) => ConnectVectors::Hyper(put(&h.norm)?),
                })
            };
            let mixer_in = connect(&layer.mixer_in)?;
            let ffn_in = connect(&layer.ffn_in)?;
            let ple = match &layer.ple {
                Some(p) => Some(PleVectors {
                    norm_key: put(&p.norm_key)?,
                    norm_query: put(&p.norm_query)?,
                    norm_conv: put(&p.norm_conv)?,
                    conv: put(&p.conv)?,
                }),
                None => None,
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
                        index: match &a.indexer {
                            Some(x) => Some((put(&x.q_norm)?, put(&x.k_norm)?)),
                            None => None,
                        },
                    }
                }
                Mixer::Kimi(_) => {
                    return Err(EngineError::Unsupported("Kimi Linear requires CPU".into()));
                }
                Mixer::DeltaNet(d) => MixerVectors::DeltaNet {
                    conv: put(&d.conv)?,
                    dt_bias: put(&d.dt_bias)?,
                    a: put(&d.a)?,
                    norm: put(&d.norm)?,
                },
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
                ple,
                mixer_in,
                mixer,
                ffn_in,
                ffn,
            });
        }
        let head_vectors = match weights.head() {
            Head::Norm(w) => ConnectVectors::Norm(put(w)?),
            Head::Hyper(h) => ConnectVectors::Hyper(put(&h.norm)?),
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
        // Qwen4's sizes (0 for any other model, whose buffers are then one float).
        let q4 = |count: usize| count.max(1);
        let hc_rank = std::iter::once(weights.head())
            .filter_map(|h| match h {
                Head::Hyper(h) => Some(h.rank),
                Head::Norm(_) => None,
            })
            .chain(weights.layers().iter().flat_map(|l| {
                [&l.mixer_in, &l.ffn_in]
                    .into_iter()
                    .filter_map(|c| match c {
                        Connect::Hyper(h) => Some(h.rank),
                        Connect::Norm(_) => None,
                    })
            }))
            .max()
            .unwrap_or(0);
        let (dn_channels, dn_value, dn_heads, slot_len) = match &qwen4 {
            Some(q) => (q.channels, q.v_heads * q.ssm_dim, q.v_heads, q.slot_len),
            None => (0, 0, 0, 0),
        };
        let (ple_width, ple_wide) = match &qwen4 {
            Some(q) if q.ple_heads > 0 => (hidden, wide),
            _ => (0, 0),
        };
        let ple_rows = vec![0u32; t * qwen4.map_or(0, |q| q.ple_heads)];
        let filled = |values: &[f32]| -> Result<Buf> {
            let buf = gpu.alloc(values.len() * 4)?;
            // SAFETY: a new buffer nothing else refers to; no kernel is running.
            unsafe { buf.view_mut::<f32>(values.len()) }.copy_from_slice(values);
            Ok(buf)
        };
        let bufs = Buffers {
            x: floats(t * wide)?,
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
            // At most ceil(assignments/16) + experts descriptors (three words each).
            expert_map: gpu.alloc(
                4 * (1 + t * moe_k + 3 * ((t * moe_k).div_ceil(16) + moe_experts.min(256))),
            )?,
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
            xn: floats(q4(t * wide))?,
            down: floats(q4(t * (hc_rank + streams)))?,
            inject_raw: floats(q4(t * streams))?,
            lo: floats(q4(t * hc_rank))?,
            inject: floats(q4(t * streams))?,
            hc_gate: floats(q4(t * wide))?,
            joined: floats(q4(t * (dn_channels + dn_value).max(2 * dn_heads)))?,
            qkv: floats(q4(t * dn_channels))?,
            z: floats(q4(t * dn_value))?,
            beta: floats(q4(t * dn_heads))?,
            alpha: floats(q4(t * dn_heads))?,
            conv_out: floats(q4(t * dn_channels))?,
            dn_out: floats(q4(t * dn_value))?,
            state: floats(q4(opts.state_slots * slot_len))?,
            token_slot: gpu.alloc(t * 4)?,
            emb: floats(q4(t * ple_width))?,
            ple_key: floats(q4(t * ple_wide))?,
            ple_value: floats(q4(t * ple_width))?,
            ple_query: floats(q4(t * ple_wide))?,
            gated: floats(q4(t * ple_wide))?,
            normalized: floats(q4(t * ple_wide))?,
            idx_q: floats(t * index_q)?,
            idx_k: floats(t * index_dim)?,
            idx_scratch: floats(t * index_dim)?,
            scores: floats(t * max_groups)?,
            chosen: gpu.alloc(t * max_groups * 4)?,
            cells: gpu.alloc(t * index_cap * 4)?,
            lens: gpu.alloc(t * 4)?,
            counters: gpu.alloc(8)?,
        };
        // SAFETY: a new buffer nothing else refers to; no kernel is running.
        unsafe { bufs.counters.view_mut::<u32>(2) }.fill(0);
        Ok(MetalBackend {
            residency,
            pool_buf: None,
            weights_bufs,
            bufs,
            gpu,
            grouped: false,
            simd_delta: false,
            delta_rows: false,
            simd_q8: false,
            wide_q8: false,
            narrow_q8: false,
            large_q8: false,
            split_q8: false,
            token_major_attention: false,
            adaptive: false,
            fused: false,
            paired_gate: false,
            pool: None,
            weights,
            opts,
            layout,
            gpu_seconds: 0.0,
            host_timing: false,
            layer_vectors,
            head_vectors,
            qwen4,
            book,
            ple_rows,
            advice: Advisor::new(),
            sparse,
            index_cap,
            max_groups,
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
        let (weights_buf, weight_offset) = self.weights_buf(m)?;
        let few = tokens <= GEMV_TOKENS;
        let kernel = if few {
            gemv_kernel(m.dtype)?
        } else if self.simd_q8
            && m.dtype == Dtype::Q8_0
            && m.cols % 32 == 0
            && self.gpu.width(Kernel::DenseSimdQ8) == 32
            && self.gpu.max_group(Kernel::DenseSimdQ8) >= TILE_THREADS
        {
            if self.large_q8
                && bias.is_none()
                && large_projection(m.rows, m.cols, tokens)
                && self.gpu.width(Kernel::LargeQ8) == 32
                && self.gpu.max_group(Kernel::LargeQ8) >= TILE_THREADS
            {
                Kernel::LargeQ8
            } else if self.narrow_q8
                && narrow_projection(m.rows, m.cols, tokens)
                && self.gpu.width(Kernel::NarrowQ8) == 32
                && self.gpu.max_group(Kernel::NarrowQ8) >= TILE_THREADS
            {
                Kernel::NarrowQ8
            } else if self.wide_q8
                && tokens >= 64
                && self.gpu.width(Kernel::WideQ8) == 32
                && self.gpu.max_group(Kernel::WideQ8) >= 256
            {
                Kernel::WideQ8
            } else {
                Kernel::DenseSimdQ8
            }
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
            weight_offset,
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
            Grid::Shared(
                threads,
                gemv_shared_bytes(group_rows, m.cols),
                m.rows.div_ceil(group_rows),
                tokens,
                1,
            )
        } else {
            projection_grid(kernel, m.rows, tokens)
        };
        pass.run(
            kernel,
            &params,
            &[
                (weights_buf, 0),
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
    /// A nonzero tile bound selects the shared expert map for supported formats.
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
        tiles: usize,
    ) -> Result<()> {
        let (weights_buf, weight_offset) = self.weights_buf(m)?;
        let kernel = gemv_kernel(m.dtype)?;
        let (group_rows, threads) = gemv_shape(
            m.cols,
            self.gpu.width(kernel),
            self.gpu.max_group(kernel).min(self.gemv_threads),
        );
        let params = GemvParams {
            weight_offset,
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
        if let Some(grouped) = grouped_kernel(m.dtype, self.adaptive).filter(|_| tiles != 0) {
            pass.run(
                grouped,
                &params,
                &[(weights_buf, 0), (x, 0), (y, 0), (&self.bufs.expert_map, 0)],
                Grid::Sized(128, m.rows.div_ceil(64), tiles, 1),
            );
            return Ok(());
        }
        pass.run(
            kernel,
            &params,
            &[
                (weights_buf, 0),
                (x, 0),
                (y, 0),
                (&self.bufs.vectors, 0),
                (&self.bufs.picks, 0),
            ],
            Grid::Shared(
                threads,
                gemv_shared_bytes(group_rows, m.cols),
                m.rows.div_ceil(group_rows),
                rows,
                1,
            ),
        );
        Ok(())
    }

    /// Encodes the whole forward pass of a checked batch whose host-side inputs are in place.
    /// Sparse attention's choice for every token of the batch (cpu/sparse.rs, steps 1 to 5):
    /// the raw keys and the pooled keys of the groups the batch completes go into the pool,
    /// and each token's chosen positions into `cells` and `lens`.
    #[allow(clippy::too_many_arguments)]
    fn index_select(
        &self,
        pass: &Pass<'_>,
        x: &IndexerBlock,
        rope_dims: usize,
        q_norm: u32,
        k_norm: u32,
        t: usize,
        pool_buf: &Buf,
    ) -> Result<()> {
        let b = &self.bufs;
        let layout = &self.layout;
        let il = x.index_layer as usize;
        let threads = self.gpu.max_group(Kernel::IndexSelect).min(256);
        let params = IndexParams {
            slot_bytes: self.pool()?.slot_bytes() as u64,
            raw_base: layout.index_raw_offset(il, 0) as u64,
            pool_base: layout.index_pool_offset(il, 0) as u64,
            key_bytes: layout.index_key_bytes() as u32,
            dim: x.head_dim as u32,
            heads: x.heads as u32,
            pool: x.pool as u32,
            best: (x.top_k / x.pool) as u32,
            block_tokens: layout.block_tokens,
            f16: u32::from(layout.dtype == KvDtype::F16),
            tokens: t as u32,
            rope_dims: rope_dims as u32,
            cap: self.index_cap as u32,
            max_groups: self.max_groups as u32,
            threads: threads as u32,
            eps: self.weights.config().rms_norm_eps,
            scale: 1.0 / (x.head_dim as f32).sqrt(),
            k_norm_offset: k_norm,
            _pad: 0,
        };
        self.gemv(pass, &x.k, &b.n, &b.idx_k, None, t)?;
        self.gemv(pass, &x.q, &b.n, &b.idx_q, None, t)?;
        // 1. Raw keys, as they are.
        pass.run(
            Kernel::IndexStoreRaw,
            &params,
            &[(&b.idx_k, 0), (pool_buf, 0), (&b.slot_mapping, 0)],
            Grid::Threads(x.head_dim, t, 1),
        );
        // 3. Queries, normed and turned (half-split, the first `rope_dims` dimensions).
        let width = self.gpu.width(Kernel::Norm);
        let groups = norm_groups_for(x.head_dim, width, self.gpu.max_group(Kernel::Norm));
        let norm = NormParams {
            hidden: x.head_dim as u32,
            src_first: 0,
            dst_first: 0,
            has_delta: 0,
            threads: (groups * width) as u32,
            weight_offset: q_norm,
            eps: self.weights.config().rms_norm_eps,
            groups: groups as u32,
            weight_rows: 1,
        };
        pass.run(
            Kernel::Norm,
            &norm,
            &[(&b.idx_q, 0), (&b.idx_q, 0), (&b.idx_q, 0), (&b.vectors, 0)],
            Grid::Sized(groups * width, t * x.heads, 1, 1),
        );
        let rope = RopeParams {
            heads: x.heads as u32,
            head_dim: x.head_dim as u32,
            half_split: 1,
            tokens: t as u32,
            rope_dims: rope_dims as u32,
            _pad: [0; 3],
        };
        pass.run(
            Kernel::Rope,
            &rope,
            &[(&b.idx_q, 0), (&b.rope, 0), (&b.positions, 0)],
            Grid::Threads(rope_dims / 2, x.heads, t),
        );
        // 2. The pooled keys of the groups the batch completes.
        pass.run(
            Kernel::IndexPoolKeys,
            &params,
            &[
                (pool_buf, 0),
                (&b.positions, 0),
                (&b.table_offsets, 0),
                (&b.block_tables, 0),
                (&b.rope, 0),
                (&b.vectors, 0),
                (&b.idx_scratch, 0),
            ],
            Grid::Threads(t, 1, 1),
        );
        // 4 and 5. Scores and choices.
        pass.run(
            Kernel::IndexSelect,
            &params,
            &[
                (&b.idx_q, 0),
                (pool_buf, 0),
                (&b.positions, 0),
                (&b.table_offsets, 0),
                (&b.block_tables, 0),
                (&b.scores, 0),
                (&b.chosen, 0),
                (&b.cells, 0),
                (&b.lens, 0),
                (&b.counters, 0),
            ],
            Grid::Sized(threads, t, 1, 1),
        );
        Ok(())
    }

    /// How many choices sparse attention has made, and how many of them a tie decided (equal
    /// scores on both sides of the budget, which llama.cpp breaks its own way), since the
    /// backend was built.
    pub fn sparse_choices(&self) -> (u64, u64) {
        // SAFETY: no kernel is running between batches, and nothing else views the counters.
        let c = unsafe { self.bufs.counters.view::<u32>(2) };
        (u64::from(c[0]), u64::from(c[1]))
    }

    /// Turns the profile mode on or off (stage 8 part A), and clears the profile and
    /// [`gpu_seconds`](Self::gpu_seconds). In the profile mode every kernel call is a command
    /// buffer of its own, waited for, so a batch is much slower; the kernels, their order and
    /// so the results are unchanged. A batch that fails part-way has run the calls before the
    /// failure (with the mode off, a batch that fails while it is built runs none); a failed
    /// batch leaves its state slots unusable in either mode.
    ///
    /// The profile mode encodes concurrent sections serially, so each kernel's time is its
    /// time alone; what running them together saves shows only in `gpu_seconds` with the mode
    /// off.
    pub fn set_profile(&mut self, on: bool) {
        self.gpu.set_profiling(on);
        self.gpu_seconds = 0.0;
    }

    /// Opt in to grouped K-quant expert prefill. SIMD matrix reductions can
    /// round differently from the default, batch-invariant reference path.
    pub fn set_grouped_experts(&mut self, enabled: bool) {
        self.grouped = enabled;
    }

    /// Enable Stage 8B.3 and 8B.4 independently. These use a different
    /// reduction order during prefill, so both are disabled by default.
    pub fn set_simd_prefill(&mut self, delta: bool, q8: bool) {
        self.simd_delta = delta;
        self.simd_q8 = q8;
    }

    /// Share each SIMD DeltaNet input across four state rows in prefill.
    pub fn set_delta_rows(&mut self, enabled: bool) {
        self.delta_rows = enabled;
    }

    /// Stage 8B.5 and 8B.6 variants of the SIMD Q8 and grouped MoE paths.
    pub fn set_prefill_tiles(&mut self, wide_q8: bool, adaptive: bool) {
        self.wide_q8 = wide_q8;
        self.adaptive = adaptive;
    }

    /// Report CPU stages without serializing individual GPU kernels.
    pub fn set_host_timing(&mut self, enabled: bool) {
        self.host_timing = enabled;
    }

    /// Write joined Q8 QKV and gate projections directly into their consumers.
    pub fn set_split_q8(&mut self, enabled: bool) {
        self.split_q8 = enabled;
    }

    /// Enable 32x64 tiles for large Q8 QKV and output projections.
    pub fn set_large_q8(&mut self, enabled: bool) {
        self.large_q8 = enabled;
    }

    /// Enable 32x32 tiles for deep Q8 projections with few output rows.
    pub fn set_narrow_q8(&mut self, enabled: bool) {
        self.narrow_q8 = enabled;
    }

    /// Schedule neighboring prefill queries together to reuse KV pages.
    pub fn set_token_major_attention(&mut self, enabled: bool) {
        self.token_major_attention = enabled;
    }

    /// Reuse packed data across adjacent Q4_K and Q5_K gate/up sub-blocks.
    pub fn set_paired_gate(&mut self, enabled: bool) {
        self.paired_gate = enabled;
    }

    /// Fuse matching gate and up projections and SwiGLU in adaptive MoE prefill.
    pub fn set_fused_experts(&mut self, enabled: bool) {
        self.fused = enabled;
    }

    /// Whether the MoE block's independent calls may run together (on by default). Off, they
    /// run one after another in the same order, which gives the same bits: for comparing a
    /// build with itself.
    #[doc(hidden)]
    pub fn set_concurrency(&mut self, on: bool) {
        self.gpu.set_concurrency(on);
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

    /// GPU time by kernel since the profile was last set: the kernels called at least once,
    /// the most time first. Empty unless the profile mode was on.
    pub fn profile(&self) -> Vec<KernelTime> {
        let mut rows: Vec<KernelTime> = self
            .gpu
            .profile()
            .into_iter()
            .zip(gpu::KERNEL_NAMES)
            .filter(|((calls, _), _)| *calls > 0)
            .map(|((calls, seconds), kernel)| KernelTime {
                kernel,
                calls,
                seconds,
            })
            .collect();
        rows.sort_by(|a, b| b.seconds.total_cmp(&a.seconds));
        rows
    }

    /// GPU seconds of the batches run since the backend was built or the profile was last
    /// set. In the profile mode the calls' times are in [`profile`](Self::profile) instead.
    pub fn gpu_seconds(&self) -> f64 {
        self.gpu_seconds
    }

    /// Bytes of the model's files shared with the GPU: the ranges that hold the matrices the
    /// kernels read (stage 8 part D1). macOS wires each range whole once a kernel reads it.
    pub fn shared_weight_bytes(&self) -> usize {
        self.weights_bufs.iter().map(|(_, s, e, _)| e - s).sum()
    }

    /// The ranges of the model's files shared with the GPU: `(file, start, end)`.
    pub fn shared_weight_ranges(&self) -> Vec<(u32, usize, usize)> {
        self.weights_bufs
            .iter()
            .map(|&(part, start, end, _)| (part, start, end))
            .collect()
    }

    /// The buffer that holds `m`, and `m`'s offset in it.
    fn weights_buf(&self, m: &Matrix) -> Result<(&Buf, u64)> {
        self.weights_bufs
            .iter()
            .find(|(part, start, end, _)| {
                *part == m.part && *start <= m.offset && m.offset + m.len_bytes() <= *end
            })
            .map(|(_, start, _, buf)| (buf, (m.offset - start) as u64))
            .ok_or_else(|| {
                fault(format!(
                    "a matrix at byte {} of file {} is in no range shared with the GPU",
                    m.offset, m.part
                ))
            })
    }

    fn qwen4_dims(&self) -> Result<Qwen4Dims> {
        self.qwen4
            .ok_or_else(|| fault("a Qwen4 block in a model without Qwen4's sizes".into()))
    }

    /// RMS norms of `rows` rows of `hidden`, from row `first` of `src` into `dst`, row `r`
    /// with the weights at `weight` plus `(r % weight_rows) * hidden` (Qwen4's norms, a row of
    /// weights per stream). `src` and `dst` may be the same buffer.
    #[allow(clippy::too_many_arguments)]
    fn norm_rows(
        &self,
        pass: &Pass<'_>,
        src: &Buf,
        first: usize,
        dst: &Buf,
        rows: usize,
        weight: u32,
        weight_rows: usize,
    ) {
        let cfg = self.weights.config();
        let hidden = cfg.hidden_size as usize;
        let width = self.gpu.width(Kernel::Norm);
        let groups = norm_groups_for(hidden, width, self.gpu.max_group(Kernel::Norm));
        let params = NormParams {
            hidden: hidden as u32,
            src_first: first as u32,
            dst_first: 0,
            has_delta: 0,
            threads: (groups * width) as u32,
            weight_offset: weight,
            eps: cfg.rms_norm_eps,
            groups: groups as u32,
            weight_rows: weight_rows as u32,
        };
        pass.run(
            Kernel::Norm,
            &params,
            &[(src, 0), (src, 0), (dst, 0), (&self.bufs.vectors, 0)],
            Grid::Sized(groups * width, rows, 1, 1),
        );
    }

    /// A hyper-connection mix of the streams of tokens `first..first + count` (cpu/hyper.rs),
    /// into rows `0..count` of `n`, and (unless the mix has none) their injects into `inject`.
    /// `norm` is where the mix's norms are in the vectors buffer.
    fn hyper_mix(
        &self,
        pass: &Pass<'_>,
        h: &HyperMix,
        norm: u32,
        first: usize,
        count: usize,
    ) -> Result<()> {
        let q = self.qwen4_dims()?;
        let b = &self.bufs;
        let hidden = self.weights.config().hidden_size as usize;
        let streams = q.streams;
        self.norm_rows(
            pass,
            &b.x,
            first * streams,
            &b.xn,
            count * streams,
            norm,
            streams,
        );
        self.gemv(pass, &h.down, &b.xn, &b.down, None, count)?;
        let finish = |src: &Buf, width: usize, rank: usize| {
            let params = HcParams {
                hidden: hidden as u32,
                streams: streams as u32,
                tokens: count as u32,
                width: width as u32,
                rank: rank as u32,
                _pad: [0; 3],
            };
            pass.run(
                Kernel::HcDownFinish,
                &params,
                &[(src, 0), (&b.lo, 0), (&b.inject, 0)],
                Grid::Threads(width, count, 1),
            );
        };
        match &h.inject {
            Inject::InDown => finish(&b.down, h.rank + streams, h.rank),
            Inject::None => finish(&b.down, h.rank, h.rank),
            Inject::Separate(m) => {
                finish(&b.down, h.rank, h.rank);
                self.gemv(pass, m, &b.xn, &b.inject_raw, None, count)?;
                finish(&b.inject_raw, streams, 0);
            }
        }
        self.gemv(pass, &h.up, &b.lo, &b.hc_gate, None, count)?;
        let params = HcParams {
            hidden: hidden as u32,
            streams: streams as u32,
            tokens: count as u32,
            width: 0,
            rank: 0,
            _pad: [0; 3],
        };
        pass.run(
            Kernel::HcMixed,
            &params,
            &[(&b.xn, 0), (&b.hc_gate, 0), (&b.n, 0)],
            Grid::Threads(hidden, count, 1),
        );
        Ok(())
    }

    /// Every stream of every token gains the block's output, in `proj`, weighted by the
    /// inject of the mix that fed the block.
    fn hyper_combine(&self, pass: &Pass<'_>, t: usize) -> Result<()> {
        let q = self.qwen4_dims()?;
        let b = &self.bufs;
        let hidden = self.weights.config().hidden_size as usize;
        let params = HcParams {
            hidden: hidden as u32,
            streams: q.streams as u32,
            tokens: t as u32,
            width: 0,
            rank: 0,
            _pad: [0; 3],
        };
        pass.run(
            Kernel::HcCombine,
            &params,
            &[(&b.x, 0), (&b.proj, 0), (&b.inject, 0)],
            Grid::Threads(q.streams * hidden, t, 1),
        );
        Ok(())
    }

    /// A pair of products of `n`: one joined matrix, split by columns into `a` (the first
    /// `a_width`) and `b`, or two matrices.
    #[allow(clippy::too_many_arguments)]
    fn pair(
        &self,
        pass: &Pass<'_>,
        pair: &Pair,
        a: &Buf,
        a_width: usize,
        b_out: &Buf,
        b_width: usize,
        t: usize,
    ) -> Result<()> {
        let b = &self.bufs;
        match pair {
            Pair::Joined(m)
                if self.split_q8
                    && self.large_q8
                    && self.simd_q8
                    && m.dtype == Dtype::Q8_0
                    && large_projection(m.rows, m.cols, t)
                    && a_width + b_width == m.rows
                    && a_width % 32 == 0
                    && b_width % 32 == 0
                    && self.gpu.width(Kernel::SplitQ8) == 32
                    && self.gpu.max_group(Kernel::SplitQ8) >= TILE_THREADS =>
            {
                let (weights, weight_offset) = self.weights_buf(m)?;
                let params = SplitQ8Params {
                    weight_offset,
                    cols: m.cols as u32,
                    row_bytes: m.row_bytes as u32,
                    tokens: t as u32,
                    first: a_width as u32,
                    second: b_width as u32,
                    _pad: 0,
                };
                pass.run(
                    Kernel::SplitQ8,
                    &params,
                    &[(weights, 0), (&b.n, 0), (a, 0), (b_out, 0)],
                    projection_grid(Kernel::SplitQ8, m.rows, t),
                );
            }
            Pair::Joined(m) => {
                self.gemv(pass, m, &b.n, &b.joined, None, t)?;
                let width = a_width + b_width;
                pass.run(
                    Kernel::SplitColumns,
                    &[width as u32, a_width as u32, t as u32],
                    &[(&b.joined, 0), (a, 0), (b_out, 0)],
                    Grid::Threads(width, t, 1),
                );
            }
            Pair::Split(ma, mb) => {
                self.gemv(pass, ma, &b.n, a, None, t)?;
                self.gemv(pass, mb, &b.n, b_out, None, t)?;
            }
        }
        Ok(())
    }

    /// The gated delta net (cpu/delta_net.rs) on the tokens' slots; the output projection
    /// lands in `proj`.
    #[allow(clippy::too_many_arguments)]
    fn delta_net(
        &self,
        pass: &Pass<'_>,
        d: &DeltaNetBlock,
        conv: u32,
        dt_bias: u32,
        a: u32,
        norm: u32,
        t: usize,
    ) -> Result<()> {
        let q = self.qwen4_dims()?;
        let b = &self.bufs;
        let value_dim = q.v_heads * q.ssm_dim;
        self.pair(pass, &d.qkvz, &b.qkv, q.channels, &b.z, value_dim, t)?;
        self.pair(
            pass,
            &d.beta_alpha,
            &b.beta,
            q.v_heads,
            &b.alpha,
            q.v_heads,
            t,
        )?;
        let width = self.gpu.width(Kernel::DeltaRule);
        let threads = q.ssm_dim.div_ceil(width) * width;
        let params = DeltaParams {
            k_heads: q.k_heads as u32,
            v_heads: q.v_heads as u32,
            head_dim: q.ssm_dim as u32,
            taps: q.conv_kernel as u32,
            channels: q.channels as u32,
            tokens: t as u32,
            slot_len: q.slot_len as u32,
            layer_base: (d.state as usize * q.layer_len) as u32,
            conv_len: q.conv_len as u32,
            conv_offset: conv,
            dt_offset: dt_bias,
            a_offset: a,
            norm_offset: norm,
            eps: self.weights.config().rms_norm_eps,
            groups: (threads / width) as u32,
            _pad: 0,
        };
        pass.run(
            Kernel::DeltaConv,
            &params,
            &[
                (&b.qkv, 0),
                (&b.state, 0),
                (&b.token_slot, 0),
                (&b.vectors, 0),
                (&b.conv_out, 0),
            ],
            Grid::Threads(q.channels, 1, 1),
        );
        pass.run(
            Kernel::DeltaL2,
            &params,
            &[(&b.conv_out, 0)],
            Grid::Threads(2 * q.k_heads, t, 1),
        );
        let (rule, groups) = if self.delta_rows {
            (Kernel::DeltaRows128, 32)
        } else {
            (Kernel::DeltaSimd128, 128)
        };
        if self.simd_delta
            && t > GEMV_TOKENS
            && q.ssm_dim == 128
            && self.gpu.width(rule) == 32
            && self.gpu.width(Kernel::DeltaGate128) == 32
        {
            pass.run(
                rule,
                &params,
                &[
                    (&b.conv_out, 0),
                    (&b.beta, 0),
                    (&b.alpha, 0),
                    (&b.state, 0),
                    (&b.token_slot, 0),
                    (&b.vectors, 0),
                    (&b.dn_out, 0),
                ],
                Grid::Groups(groups, q.v_heads, 1),
            );
            pass.run(
                Kernel::DeltaGate128,
                &params,
                &[(&b.z, 0), (&b.vectors, 0), (&b.dn_out, 0)],
                Grid::Groups(q.v_heads, t, 1),
            );
        } else {
            pass.run(
                Kernel::DeltaRule,
                &params,
                &[
                    (&b.conv_out, 0),
                    (&b.z, 0),
                    (&b.beta, 0),
                    (&b.alpha, 0),
                    (&b.state, 0),
                    (&b.token_slot, 0),
                    (&b.vectors, 0),
                    (&b.dn_out, 0),
                ],
                Grid::Sized(threads, q.v_heads, 1, 1),
            );
        }
        self.gemv(pass, &d.out, &b.dn_out, &b.proj, None, t)
    }

    /// The n-gram embeddings (cpu/ple.rs), added to the residual streams. The rows were
    /// gathered into `emb` on the host.
    fn ple(&self, pass: &Pass<'_>, p: &PleBlock, v: &PleVectors, t: usize) -> Result<()> {
        let q = self.qwen4_dims()?;
        let b = &self.bufs;
        let hidden = self.weights.config().hidden_size as usize;
        let streams = q.streams;
        self.gemv(pass, &p.key, &b.emb, &b.ple_key, None, t)?;
        self.gemv(pass, &p.value, &b.emb, &b.ple_value, None, t)?;
        let rows = t * streams;
        self.norm_rows(pass, &b.ple_key, 0, &b.ple_key, rows, v.norm_key, streams);
        self.norm_rows(pass, &b.x, 0, &b.ple_query, rows, v.norm_query, streams);
        let width = self.gpu.width(Kernel::PleGate);
        let groups = norm_groups_for(hidden, width, self.gpu.max_group(Kernel::PleGate));
        let params = PleParams {
            hidden: hidden as u32,
            streams: streams as u32,
            tokens: t as u32,
            taps: (p.conv.len() / (streams * hidden)) as u32,
            dilation: q.ngram as u32,
            slot_len: q.slot_len as u32,
            hist_base: q.ple_hist_base as u32,
            conv_offset: v.conv,
            groups: groups as u32,
            threads: (groups * width) as u32,
            _pad: [0; 2],
        };
        pass.run(
            Kernel::PleGate,
            &params,
            &[
                (&b.ple_key, 0),
                (&b.ple_query, 0),
                (&b.ple_value, 0),
                (&b.gated, 0),
            ],
            Grid::Sized(groups * width, streams, t, 1),
        );
        self.norm_rows(pass, &b.gated, 0, &b.normalized, rows, v.norm_conv, streams);
        pass.run(
            Kernel::PleConv,
            &params,
            &[
                (&b.normalized, 0),
                (&b.gated, 0),
                (&b.x, 0),
                (&b.state, 0),
                (&b.token_slot, 0),
                (&b.vectors, 0),
            ],
            Grid::Threads(streams * hidden, 1, 1),
        );
        Ok(())
    }

    /// Writes the batch's index arrays, embeddings and (Qwen4) slots where the kernels read
    /// them, then encodes and runs the pass. The batch has been checked.
    fn run_batch(&mut self, batch: &ExecutionBatch) -> Result<()> {
        let cfg = self.weights.config();
        let t = batch.num_tokens();
        let hidden = cfg.hidden_size as usize;
        let streams = self.qwen4.map_or(1, |q| q.streams);
        let wide = streams * hidden;
        let clock = || self.host_timing.then(Instant::now);
        let start = clock();
        if let (Some(book), Some(q)) = (self.book.as_mut(), self.qwen4) {
            let len = q.slot_len;
            // SAFETY: no kernel is running, since the previous batch was waited for, and this
            // is the buffer's one view, alive only inside this block.
            let state = unsafe { self.bufs.state.view_mut::<f32>(self.opts.state_slots * len) };
            book.start(batch, |s| state[s * len..(s + 1) * len].fill(0.0));
            if let Some(qc) = &cfg.qwen4 {
                book.hash_ple(qc, batch, &mut self.ple_rows);
            }
            // SAFETY: as above.
            unsafe { self.bufs.token_slot.view_mut::<u32>(t) }
                .copy_from_slice(&book.token_slot()[..t]);
        }
        let hints = clock();
        // Hint every row the gathers below read, so that their page faults overlap (the
        // rows are read only after the index copies and the embeddings' dequantising).
        self.advice.advise(
            &self.weights,
            self.weights.embed(),
            &batch.token_ids,
            Table::Embedding,
        );
        if let (Some(p), Some(q)) = (
            self.weights.layers().iter().find_map(|l| l.ple.as_ref()),
            self.qwen4,
        ) {
            let rows = &self.ple_rows[..t * q.ple_heads];
            self.advice
                .advise(&self.weights, &p.table, rows, Table::Ngram);
        }
        let gather = clock();
        let b = &self.bufs;
        // SAFETY: all the views below: no kernel is running, since the previous batch was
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
            // The token embeddings; with hyper-connections, a copy in every stream.
            let x = b.x.view_mut::<f32>(t * wide);
            let embed = self.weights.embed();
            for (i, &id) in batch.token_ids.iter().enumerate() {
                let row = &mut x[i * wide..(i + 1) * wide];
                dequantize_row(
                    embed.dtype,
                    self.weights.row_bytes(embed, id as usize),
                    &mut row[..hidden],
                )?;
                for s in 1..streams {
                    row.copy_within(..hidden, s * hidden);
                }
            }
            // The n-gram embeddings' rows, head after head (one layer has them).
            if let (Some(p), Some(q)) = (
                self.weights.layers().iter().find_map(|l| l.ple.as_ref()),
                self.qwen4,
            ) {
                let (heads, hd) = (q.ple_heads, q.ple_head_dim);
                let emb = b.emb.view_mut::<f32>(t * hidden);
                for i in 0..t {
                    for h in 0..heads {
                        let row = self.ple_rows[i * heads + h] as usize;
                        if row >= p.table.rows {
                            return Err(fault(format!(
                                "n-gram row {row} is past the table's {} rows",
                                p.table.rows
                            )));
                        }
                        let out = &mut emb[i * hidden + h * hd..i * hidden + (h + 1) * hd];
                        dequantize_row(p.table.dtype, self.weights.row_bytes(&p.table, row), out)?;
                        if p.table_scale != 1.0 {
                            out.iter_mut().for_each(|v| *v *= p.table_scale);
                        }
                    }
                }
            }
        }

        let pool_buf = self
            .pool_buf
            .as_ref()
            .ok_or_else(|| fault("the KV pool has not been allocated".to_owned()))?;
        let encode = clock();
        let mut submit = None;
        // The pool releases the temporary objects Metal makes while a command buffer is built.
        let seconds = objc2::rc::autoreleasepool(|_| -> Result<f64> {
            let pass = self.gpu.pass()?;
            self.encode(&pass, batch, pool_buf)?;
            submit = clock();
            if self.host_timing {
                pass.finish_timed(true)
            } else {
                pass.finish()
            }
        })?;
        if let (Some(begin), Some(h), Some(g), Some(e), Some(s)) =
            (start, hints, gather, encode, submit)
        {
            eprintln!(
                "host tokens={t} state_us={} hints_us={} gather_us={} encode_us={} finish_us={}",
                (h - begin).as_micros(),
                (g - h).as_micros(),
                (e - g).as_micros(),
                (s - e).as_micros(),
                s.elapsed().as_micros()
            );
        }
        self.gpu_seconds += seconds;
        Ok(())
    }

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
                weight_rows: 1,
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
                weight_rows: 1,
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
        //
        // Hyper-connections (Qwen4): a block reads a mix of the streams, and its output goes
        // back to every stream (`hyper_combine`) as soon as it is computed.
        let mut pending = false;
        let connect_in = |c: &Connect, v: ConnectVectors, pending: bool| -> Result<()> {
            match (c, v) {
                (Connect::Norm(_), ConnectVectors::Norm(w)) => norm(0, t, 0, pending, w),
                (Connect::Hyper(h), ConnectVectors::Hyper(w)) => {
                    self.hyper_mix(pass, h, w, 0, t)?
                }
                _ => return Err(fault("a connection does not match its vectors".into())),
            }
            Ok(())
        };
        // After a block: whether its output is still to be added by the next norm.
        let connect_out = |v: ConnectVectors| -> Result<bool> {
            match v {
                ConnectVectors::Norm(_) => Ok(true),
                ConnectVectors::Hyper(_) => self.hyper_combine(pass, t).map(|()| false),
            }
        };
        for (layer, lv) in self.weights.layers().iter().zip(&self.layer_vectors) {
            match (&layer.ple, &lv.ple) {
                (Some(p), Some(v)) => self.ple(pass, p, v, t)?,
                (None, None) => {}
                _ => return Err(fault("n-gram embeddings without their vectors".into())),
            }
            connect_in(&layer.mixer_in, lv.mixer_in, pending)?;
            match (&layer.mixer, &lv.mixer) {
                (
                    Mixer::DeltaNet(d),
                    MixerVectors::DeltaNet {
                        conv,
                        dt_bias,
                        a,
                        norm,
                    },
                ) => self.delta_net(pass, d, *conv, *dt_bias, *a, *norm, t)?,
                (Mixer::DeltaNet(_) | Mixer::Kimi(_), _)
                | (Mixer::Attention(_), MixerVectors::DeltaNet { .. }) => {
                    return Err(fault("a layer's mixer does not match its vectors".into()));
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
                        index,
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

                    // Sparse attention: the indexer chooses each token's positions.
                    let sparse = match (&lw.indexer, index) {
                        (Some(x), Some((q_norm, k_norm))) if self.sparse => {
                            self.index_select(
                                pass,
                                x,
                                lw.rope_dims,
                                *q_norm,
                                *k_norm,
                                t,
                                pool_buf,
                            )?;
                            true
                        }
                        _ => false,
                    };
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
                            sparse: u32::from(sparse),
                            cap: self.index_cap as u32,
                            token_major: u32::from(self.token_major_attention && t > 1),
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
                                (&b.cells, 0),
                                (&b.lens, 0),
                            ],
                            if attention.token_major != 0 {
                                Grid::Groups(count, heads as usize, segs as usize)
                            } else {
                                Grid::Groups(segs as usize, heads as usize, count)
                            },
                        );
                        pass.run(
                            Kernel::AttentionCombine,
                            &attention,
                            &[
                                (&b.partial, 0),
                                (&b.attn, 0),
                                (&b.positions, 0),
                                (&b.cells, 0),
                                (&b.lens, 0),
                            ],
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
            pending = connect_out(lv.mixer_in)?;
            connect_in(&layer.ffn_in, lv.ffn_in, pending)?;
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
                    let e0 = &m.experts[0];
                    let rows = t * k;
                    let tile_width = if self.adaptive { 32 } else { 16 };
                    let tiles = if self.grouped
                        && t >= 32
                        && m.experts.len() <= 256
                        && self.gpu.max_group(Kernel::MoeGroup) >= 256
                        && [e0.gate.dtype, e0.up.dtype, e0.down.dtype]
                            .iter()
                            .all(|&dt| {
                                grouped_kernel(dt, self.adaptive).is_some_and(|g| {
                                    self.gpu.width(g) == 32 && self.gpu.max_group(g) >= 128
                                })
                            }) {
                        rows.div_ceil(tile_width) + m.experts.len()
                    } else {
                        0
                    };
                    // A mixed-format pair keeps the independent dequantizers.
                    let gate = &e0.gate;
                    let up = &e0.up;
                    let paired = paired_gate_kernel(gate.dtype).filter(|&kernel| {
                        self.paired_gate
                            && gate.cols % 256 == 0
                            && self.gpu.width(kernel) == 32
                            && self.gpu.max_group(kernel) >= 128
                    });
                    let fusion = paired
                        .or_else(|| fused_kernel(gate.dtype))
                        .filter(|&kernel| {
                            self.fused
                                && self.adaptive
                                && tiles > 0
                                && (gate.dtype, gate.rows, gate.cols, gate.row_bytes)
                                    == (up.dtype, up.rows, up.cols, up.row_bytes)
                                && self.gpu.width(kernel) == 32
                                && self.gpu.max_group(kernel) >= 128
                        });
                    // The router and the shared expert read only `n`, so they run beside the
                    // routing and the chosen experts. Levels, separated by barriers:
                    pass.concurrent(|| {
                        // 1: what reads only `n`.
                        self.gemv(pass, &m.router, &b.n, &b.probs, None, t)?;
                        if let Some(shared) = &m.shared {
                            self.gemv(pass, &shared.ffn.gate, &b.n, &b.gate, None, t)?;
                            self.gemv(pass, &shared.ffn.up, &b.n, &b.up, None, t)?;
                        }
                        pass.barrier();
                        // 2: the routing, the shared expert's gate and its activation. The
                        // routing writes `picks`, which every matrix call binds, so none may
                        // share this level.
                        pass.run(
                            Kernel::MoeRoute,
                            &params,
                            &[(&b.probs, 0), (&b.picks, 0), (&b.pick_weights, 0)],
                            Grid::Groups(t, 1, 1),
                        );
                        if let Some(shared) = &m.shared {
                            pass.run(
                                Kernel::MoeSharedGate,
                                &params,
                                &[(&b.n, 0), (&b.vectors, 0), (&b.shared_gates, 0)],
                                Grid::Groups(t, 1, 1),
                            );
                            let count = (t * shared.ffn.gate.rows) as u32;
                            pass.run(
                                Kernel::Swiglu,
                                &count,
                                &[(&b.gate, 0), (&b.up, 0)],
                                Grid::Threads(count as usize, 1, 1),
                            );
                        }
                        pass.barrier();
                        if tiles != 0 {
                            pass.run(
                                Kernel::MoeGroup,
                                &GroupParams {
                                    experts: params.experts,
                                    k: params.k,
                                    tokens: params.tokens,
                                    tile_width: tile_width as u32,
                                },
                                &[(&b.picks, 0), (&b.expert_map, 0)],
                                Grid::Sized(256, 1, 1, 1),
                            );
                            pass.barrier();
                        }
                        // 3: the chosen experts' gate and up, and the shared expert's down.
                        if let Some(kernel) = fusion {
                            let (gate_buf, gate_offset) = self.weights_buf(gate)?;
                            let (up_buf, up_offset) = self.weights_buf(up)?;
                            let args = FusedParams {
                                gate_offset,
                                up_offset,
                                gate_stride: strides[0],
                                up_stride: strides[1],
                                rows: gate.rows as u32,
                                cols: gate.cols as u32,
                                row_bytes: gate.row_bytes as u32,
                                tokens: rows as u32,
                                x_div: k as u32,
                                _pad: 0,
                            };
                            pass.run(
                                kernel,
                                &args,
                                &[
                                    (gate_buf, 0),
                                    (&b.n, 0),
                                    (&b.expert_gate, 0),
                                    (&b.expert_map, 0),
                                    (up_buf, 0),
                                ],
                                Grid::Sized(128, gate.rows.div_ceil(32), tiles, 1),
                            );
                        } else {
                            self.gemv_experts(
                                pass,
                                &e0.gate,
                                strides[0],
                                &b.n,
                                &b.expert_gate,
                                rows,
                                k,
                                tiles,
                            )?;
                            self.gemv_experts(
                                pass,
                                &e0.up,
                                strides[1],
                                &b.n,
                                &b.expert_up,
                                rows,
                                k,
                                tiles,
                            )?;
                        }
                        if let Some(shared) = &m.shared {
                            self.gemv(pass, &shared.ffn.down, &b.gate, &b.shared_out, None, t)?;
                        }
                        Ok(())
                    })?;
                    // Serial again: the chosen experts' activation and down, then the combine.
                    if fusion.is_none() {
                        let count = (rows * e0.gate.rows) as u32;
                        pass.run(
                            Kernel::Swiglu,
                            &count,
                            &[(&b.expert_gate, 0), (&b.expert_up, 0)],
                            Grid::Threads(count as usize, 1, 1),
                        );
                    }
                    self.gemv_experts(
                        pass,
                        &e0.down,
                        strides[2],
                        &b.expert_gate,
                        &b.expert_out,
                        rows,
                        1,
                        tiles,
                    )?;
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
            pending = connect_out(lv.ffn_in)?;
        }

        // Logits, for decode rows: their tokens are the batch's last ones, one per row. The
        // norm adds the last layer's feed-forward output for those tokens (the others' keys
        // and values are already in the pool, which is all a prefill token is for).
        let decode = batch.num_decode_seqs as usize;
        if decode > 0 {
            match (self.weights.head(), self.head_vectors) {
                (Head::Norm(_), ConnectVectors::Norm(w)) => norm(t - decode, decode, 0, pending, w),
                // The head of a hyper-connected model is a mix of the decode tokens' streams.
                (Head::Hyper(h), ConnectVectors::Hyper(w)) => {
                    self.hyper_mix(pass, h, w, t - decode, decode)?;
                }
                _ => return Err(fault("the head does not match its vectors".into())),
            }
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
        let slots = self.pool()?.slots();
        let cfg = self.weights.config();
        check_batch(batch, &self.opts, cfg.vocab_size, slots)?;
        if batch.block_tables.len() > self.table_capacity {
            return Err(EngineError::Protocol(format!(
                "execution batch: block tables of {} entries, the backend was built for {}",
                batch.block_tables.len(),
                self.table_capacity
            )));
        }

        // Qwen4: the rows' state slots are checked before anything changes. A batch that fails
        // after that leaves its slots unusable.
        if let Some(book) = self.book.as_mut() {
            book.check(batch)?;
        }
        let result = self.run_batch(batch);
        if let Some(book) = self.book.as_mut() {
            match &result {
                Ok(()) => book.finish(),
                Err(_) => book.abandon(batch),
            }
        }
        result?;

        let decode = batch.num_decode_seqs as usize;
        let rows = batch.num_rows();
        let vocab = self.weights.config().vocab_size as usize;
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
    mod matmul_bench;
    use super::gpu::SHADER_SOURCE;
    use super::*;

    #[test]
    fn a_small_batch_matrix_call_sets_the_threadgroup_memory_it_uses() {
        // A float per (row, chunk), rounded up to 16 bytes.
        assert_eq!(gemv_shared_bytes(1, 2048), 32 * 4);
        assert_eq!(gemv_shared_bytes(8, 256), 8 * 4 * 4);
        assert_eq!(gemv_shared_bytes(1, 33), 16);
        assert_eq!(gemv_shared_bytes(1, 65), 16);
        assert_eq!(gemv_shared_bytes(3, 64 * 5), 64);
        assert_eq!(gemv_shared_bytes(8, 4864), 8 * 76 * 4);
        // What gemv_shape picks fits what is set, up to the widest row (16 KiB).
        assert_eq!(gemv_shared_bytes(1, GEMV_PARTS * CHUNK), GEMV_PARTS * 4);
        for cols in (1..=GEMV_PARTS * CHUNK).step_by(97) {
            let (rows, _) = gemv_shape(cols, 32, 1024);
            let bytes = gemv_shared_bytes(rows, cols);
            assert!(
                bytes >= rows * cols.div_ceil(CHUNK) * 4 && bytes % 16 == 0,
                "{cols}"
            );
            assert!(bytes <= GEMV_PARTS * 4, "{cols}");
        }
    }

    /// The small-batch kernel with the threadgroup memory set per call, from rows of one chunk
    /// to the widest row it takes (4,096 chunks, 16 KiB), several rows a threadgroup or one row
    /// in turns: each row's sum is the documented one (shaders/metal/dequant.metal: each
    /// chunk's columns by fma in order from +0, the chunks added in order from +0), computed on
    /// the host, bit for bit.
    #[test]
    fn the_small_batch_kernel_adds_as_documented_up_to_the_widest_row() {
        let gpu = Gpu::new().unwrap();
        let kernel = Kernel::GemvF32;
        let mut state = 0x1234_5678_9ABC_DEF1u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        };
        for cols in [1usize, 33, 2048, 4864, 64 * 1025, GEMV_PARTS * CHUNK] {
            let rows = 9;
            let w: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
            let x: Vec<f32> = (0..cols).map(|_| next()).collect();
            let want: Vec<u32> = w
                .chunks(cols)
                .map(|row| {
                    let mut acc = 0.0f32;
                    for (wc, xc) in row.chunks(CHUNK).zip(x.chunks(CHUNK)) {
                        let mut sum = 0.0f32;
                        for (a, b) in wc.iter().zip(xc) {
                            sum = a.mul_add(*b, sum);
                        }
                        acc += sum;
                    }
                    acc.to_bits()
                })
                .collect();
            let wb = gpu.alloc(w.len() * 4).unwrap();
            let xb = gpu.alloc(cols * 4).unwrap();
            let yb = gpu.alloc(rows * 4).unwrap();
            let vectors = gpu.alloc(16).unwrap();
            let picks = gpu.alloc(16).unwrap();
            // SAFETY: fresh buffers, no kernel running.
            unsafe {
                wb.view_mut::<f32>(w.len()).copy_from_slice(&w);
                xb.view_mut::<f32>(cols).copy_from_slice(&x);
            }
            let (group_rows, threads) = gemv_shape(
                cols,
                gpu.width(kernel),
                gpu.max_group(kernel).min(GEMV_THREADS),
            );
            let params = GemvParams {
                weight_offset: 0,
                rows: rows as u32,
                cols: cols as u32,
                row_bytes: (cols * 4) as u32,
                tokens: 1,
                has_bias: 0,
                bias_offset: 0,
                group_rows: group_rows as u32,
                threads: threads as u32,
                expert_stride: 0,
                x_div: 1,
                indirect: 0,
            };
            let pass = gpu.pass().unwrap();
            pass.run(
                kernel,
                &params,
                &[(&wb, 0), (&xb, 0), (&yb, 0), (&vectors, 0), (&picks, 0)],
                Grid::Shared(
                    threads,
                    gemv_shared_bytes(group_rows, cols),
                    rows.div_ceil(group_rows),
                    1,
                    1,
                ),
            );
            pass.finish().unwrap();
            // SAFETY: the pass has finished.
            let got = unsafe { yb.view::<u32>(rows) }.to_vec();
            assert_eq!(got, want, "{cols} columns, {group_rows} rows a threadgroup");
        }
    }

    // SAFETY for these helpers: all writes are to fresh buffers and reads
    // happen only after pass.finish(). Compare against the original shaders.
    fn prefill_data(gpu: &Gpu, count: usize, seed: usize) -> Buf {
        let b = gpu.alloc(count * 4).unwrap();
        // SAFETY: just allocated, no kernel has seen it.
        for (i, v) in unsafe { b.view_mut::<f32>(count) }.iter_mut().enumerate() {
            *v = (((i * 71 + i / 7 + seed) % 251) as f32 - 125.0) / 1024.0;
        }
        b
    }

    #[test]
    fn token_major_attention_matches_original_across_remapped_pages() {
        let gpu = Gpu::new().unwrap();
        assert_eq!(gpu.width(Kernel::Attention), 32);
        let words = |v: &[u32]| {
            let b = gpu.alloc(v.len() * 4).unwrap();
            // SAFETY: fresh buffer with exactly v.len() words.
            unsafe { b.view_mut::<u32>(v.len()) }.copy_from_slice(v);
            b
        };
        // A full segment followed by one value, a full page or a partial second page.
        let positions = words(&[64, 79, 86]);
        let offsets = words(&[0; 3]);
        let table = words(&[3, 1, 5, 0, 4, 2]);
        let q = prefill_data(&gpu, 3 * 4 * 256, 17);
        let pool = gpu.alloc(6 * 32768).unwrap();
        // SAFETY: fresh buffer. Populate both K and V with finite FP16 values.
        for (i, x) in unsafe { pool.view_mut::<u16>(6 * 16384) }
            .iter_mut()
            .enumerate()
        {
            *x = 0x3000 + ((i * 71 + i / 7) % 2047) as u16;
        }
        let run = |token_major| {
            let p = AttnParams {
                slot_bytes: 32768,
                key_base: 0,
                value_base: 16384,
                token_bytes: 1024,
                heads: 4,
                kv_heads: 2,
                head_dim: 256,
                block_tokens: 16,
                f16: 1,
                width: 32,
                tokens: 3,
                scale: 0.0625,
                first_token: 0,
                segs: 2,
                combine_threads: 256,
                combine_width: 32,
                sparse: 0,
                cap: 0,
                token_major,
            };
            let count = 3 * 4 * 2 * 258;
            let out = prefill_data(&gpu, count, 0);
            let pass = gpu.pass().unwrap();
            pass.run(
                Kernel::Attention,
                &p,
                &[
                    (&q, 0),
                    (&out, 0),
                    (&pool, 0),
                    (&positions, 0),
                    (&offsets, 0),
                    (&table, 0),
                    (&table, 0),
                    (&table, 0),
                ],
                if token_major != 0 {
                    Grid::Groups(3, 4, 2)
                } else {
                    Grid::Groups(2, 4, 3)
                },
            );
            pass.finish().unwrap();
            // SAFETY: completed pass, all segments valid.
            unsafe { out.view::<u32>(count) }.to_vec()
        };
        let expected = run(0);
        for (i, (a, b)) in expected.iter().zip(run(1)).enumerate() {
            assert_eq!(*a, b, "partial word {i}");
        }
    }

    #[test]
    fn simd_delta_matches_outputs_and_revisited_slots() {
        let gpu = Gpu::new().unwrap();
        let (t, heads, channels) = (39usize, 4usize, 1024usize);
        let slot_len = 128 * 128 * heads + 32;
        let conv = prefill_data(&gpu, t * channels, 13);
        let beta = prefill_data(&gpu, t * heads, 10);
        let alpha = prefill_data(&gpu, t * heads, 3);
        let z = prefill_data(&gpu, t * heads * 128, 42);
        let vectors = prefill_data(&gpu, 136, 7);
        let slots = gpu.alloc(t * 4).unwrap();
        // SAFETY: fresh, no GPU work submitted. Slot 2 is a canary.
        for (i, slot) in unsafe { slots.view_mut::<u32>(t) }.iter_mut().enumerate() {
            *slot = u32::from(i % 9 < 3);
        }
        let p = DeltaParams {
            k_heads: 2,
            v_heads: heads as u32,
            head_dim: 128,
            taps: 0,
            channels: channels as u32,
            tokens: t as u32,
            slot_len: slot_len as u32,
            layer_base: 16,
            conv_len: 16,
            conv_offset: 0,
            dt_offset: 0,
            a_offset: 4,
            norm_offset: 8,
            eps: 1e-6,
            groups: 4,
            _pad: 0,
        };
        let run = |variant| {
            let state = prefill_data(&gpu, slot_len * 3, 22);
            let out = prefill_data(&gpu, t * heads * 128, 99);
            let pass = gpu.pass().unwrap();
            if let Some((kernel, groups)) = variant {
                pass.run(
                    kernel,
                    &p,
                    &[
                        (&conv, 0),
                        (&beta, 0),
                        (&alpha, 0),
                        (&state, 0),
                        (&slots, 0),
                        (&vectors, 0),
                        (&out, 0),
                    ],
                    Grid::Groups(groups, heads, 1),
                );
                pass.run(
                    Kernel::DeltaGate128,
                    &p,
                    &[(&z, 0), (&vectors, 0), (&out, 0)],
                    Grid::Groups(heads, t, 1),
                );
            } else {
                pass.run(
                    Kernel::DeltaRule,
                    &p,
                    &[
                        (&conv, 0),
                        (&z, 0),
                        (&beta, 0),
                        (&alpha, 0),
                        (&state, 0),
                        (&slots, 0),
                        (&vectors, 0),
                        (&out, 0),
                    ],
                    Grid::Sized(128, heads, 1, 1),
                );
            }
            pass.finish().unwrap();
            (out, state)
        };
        let (want, old_state) = run(None);
        for variant in [(Kernel::DeltaSimd128, 128), (Kernel::DeltaRows128, 32)] {
            let (got, state) = run(Some(variant));
            for (expected, actual, count) in [
                (&want, &got, t * heads * 128),
                (&old_state, &state, slot_len * 3),
            ] {
                // SAFETY: both passes finished and no view writes to the buffers.
                let (x, y) = unsafe { (expected.view::<f32>(count), actual.view::<f32>(count)) };
                for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-5 * (1.0 + a.abs()),
                        "index {i}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn dense_q8_simd_matches_reference_on_partial_tiles_with_bias() {
        let gpu = Gpu::new().unwrap();
        let (rows, cols, tokens) = (71usize, 96usize, 77usize);
        let stride = cols / 32 * 34;
        let bytes = 16 + stride * rows;
        let w = gpu.alloc(bytes).unwrap();
        // SAFETY: fresh buffer. Use half scales 0.5 and 1 for exact binary sums.
        for (i, blk) in unsafe { w.view_mut::<u8>(bytes) }[16..]
            .chunks_exact_mut(34)
            .enumerate()
        {
            blk[..2].copy_from_slice(&[0, if i % 2 == 0 { 56 } else { 60 }]);
            for (j, v) in blk[2..].iter_mut().enumerate() {
                *v = (i * 51 + j * 73 + i * j) as u8;
            }
        }
        let x = prefill_data(&gpu, tokens * cols, 31);
        let vectors = prefill_data(&gpu, rows + 4, 24);
        for has_bias in [0, 1] {
            let params = GemvParams {
                weight_offset: 16,
                rows: rows as u32,
                cols: cols as u32,
                row_bytes: stride as u32,
                tokens: tokens as u32,
                has_bias,
                bias_offset: 4,
                group_rows: 64,
                threads: 128,
                expert_stride: 0,
                x_div: 1,
                indirect: 0,
            };
            let eval = |kernel| {
                let out = prefill_data(&gpu, rows * tokens, 0);
                let pass = gpu.pass().unwrap();
                pass.run(
                    kernel,
                    &params,
                    &[(&w, 0), (&x, 0), (&out, 0), (&vectors, 0)],
                    projection_grid(kernel, rows, tokens),
                );
                pass.finish().unwrap();
                // SAFETY: the pass is complete.
                unsafe { out.view::<f32>(rows * tokens) }.to_vec()
            };
            let expected = eval(Kernel::GemmQ8_0);
            for which in [Kernel::DenseSimdQ8, Kernel::WideQ8, Kernel::NarrowQ8] {
                let actual = eval(which);
                for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
                    assert_eq!(*a, b, "{which:?} index {i}");
                }
            }
        }
    }

    #[test]
    fn large_q8_matches_wide_on_every_simd_tail() {
        assert!(large_projection(12288, 2048, 511));
        assert!(large_projection(2048, 4096, 463));
        assert!(!large_projection(2048, 4096, 1));
        assert!(!large_projection(2047, 4096, 511));
        let gpu = Gpu::new().unwrap();
        let rows = 96usize;
        let cols = 160usize;
        let stride = cols / 32 * 34;
        let len = rows * stride + 16;
        let weights = gpu.alloc(len).unwrap();
        // SAFETY: the buffer is new and not yet bound to a GPU pass.
        for (i, b) in unsafe { weights.view_mut::<u8>(len) }[16..]
            .chunks_exact_mut(34)
            .enumerate()
        {
            b[..2].copy_from_slice(&[i as u8, 40 + (i % 10) as u8]);
            for (j, v) in b[2..].iter_mut().enumerate() {
                *v = (i * 73 + j * 31 + i * j) as u8;
            }
        }
        let x = prefill_data(&gpu, 128 * cols, 17);
        for tokens in [64usize, 65, 79, 80, 81, 95, 96, 97, 111, 112, 113, 127, 128] {
            let p = GemvParams {
                weight_offset: 16,
                rows: rows as u32,
                cols: cols as u32,
                row_bytes: stride as u32,
                tokens: tokens as u32,
                has_bias: 0,
                bias_offset: 0,
                group_rows: 64,
                threads: 128,
                expert_stride: 0,
                x_div: 1,
                indirect: 0,
            };
            let run = |kernel| {
                let out = prefill_data(&gpu, 128 * rows, 9);
                let pass = gpu.pass().unwrap();
                pass.run(
                    kernel,
                    &p,
                    &[(&weights, 0), (&x, 0), (&out, 0), (&x, 0)],
                    projection_grid(kernel, rows, tokens),
                );
                pass.finish().unwrap();
                // SAFETY: the pass finished. Include padding to detect excess stores.
                unsafe { out.view::<u32>(128 * rows) }.to_vec()
            };
            let joined = run(Kernel::LargeQ8);
            assert!(run(Kernel::WideQ8) == joined, "tokens={tokens}");
            for first in [32, 64] {
                let second = rows - first;
                let a = gpu.alloc(129 * first * 4).unwrap();
                let b = gpu.alloc(129 * second * 4).unwrap();
                let params = SplitQ8Params {
                    weight_offset: p.weight_offset,
                    cols: p.cols,
                    row_bytes: p.row_bytes,
                    tokens: p.tokens,
                    first: first as u32,
                    second: second as u32,
                    _pad: 0,
                };
                let pass = gpu.pass().unwrap();
                pass.run(
                    Kernel::SplitQ8,
                    &params,
                    &[(&weights, 0), (&x, 0), (&a, 0), (&b, 0)],
                    projection_grid(Kernel::SplitQ8, rows, tokens),
                );
                pass.finish().unwrap();
                for (buf, width, offset) in [(&a, first, 0), (&b, second, first)] {
                    // SAFETY: the GPU has completed and each allocation has 129 rows.
                    let bits = unsafe { buf.view::<u32>(129 * width) };
                    for t in 0..tokens {
                        let start = t * rows + offset;
                        assert_eq!(
                            &bits[t * width..(t + 1) * width],
                            &joined[start..start + width]
                        );
                    }
                    assert!(bits[tokens * width..].iter().all(|&x| x == 0));
                }
            }
        }
    }

    #[test]
    fn grouped_experts_preserve_assignment_order_and_partial_tiles() {
        let gpu = Gpu::new().unwrap();
        // A hot expert, an empty expert, a singleton, and a partial output tile.
        // Two K blocks per weight row exercise offsets across superblocks.
        let (tokens, k, experts, rows, cols) = (137usize, 2usize, 5usize, 67usize, 512usize);
        let n = k * tokens;
        let tiles = n.div_ceil(16) + experts;
        let picks = gpu.alloc(n * 4).unwrap();
        let map = gpu.alloc((1 + n + tiles * 3) * 4).unwrap();
        let vectors = gpu.alloc(4).unwrap();
        let x = gpu.alloc(n * cols * 4).unwrap();
        let reference = gpu.alloc(n * rows * 4).unwrap();
        let actual = gpu.alloc(n * rows * 4).unwrap();
        // SAFETY: fresh buffers with no GPU access.
        unsafe {
            for (i, p) in picks.view_mut::<u32>(n).iter_mut().enumerate() {
                *p = if i % 2 == 0 {
                    4
                } else if i == 1 {
                    1
                } else {
                    (i % 3).min(1) as u32 * 2
                };
            }
            for (i, a) in x.view_mut::<f32>(n * cols).iter_mut().enumerate() {
                *a = (i % 7) as f32 - 3.0;
            }
        }
        for adaptive in [false, true] {
            let width = if adaptive { 32 } else { 16 };
            let route = GroupParams {
                experts: experts as u32,
                k: k as u32,
                tokens: tokens as u32,
                tile_width: width,
            };
            let pass = gpu.pass().unwrap();
            pass.run(
                Kernel::MoeGroup,
                &route,
                &[(&picks, 0), (&map, 0)],
                Grid::Sized(256, 1, 1, 1),
            );
            pass.finish().unwrap();
            // SAFETY: the grouping pass has completed.
            let index = unsafe { map.view::<u32>(1 + n + tiles * 3) };
            let mut ids = index[1..=n].to_vec();
            ids.sort_unstable();
            assert_eq!(ids, (0..n as u32).collect::<Vec<_>>());
            let mut next = 0;
            for tile in index[1 + n..][..index[0] as usize * 3].chunks_exact(3) {
                assert_eq!(tile[1] as usize, next);
                assert!((1..=width).contains(&tile[2]));
                next += tile[2] as usize;
            }
            assert_eq!(next, n);
            for (dtype, block) in [
                (Dtype::Q4_K, 144usize),
                (Dtype::Q5_K, 176),
                (Dtype::Q6_K, 210),
            ] {
                let row_bytes = 2 * block;
                let stride = rows * row_bytes;
                let bytes = experts * stride + 16;
                let w = gpu.alloc(bytes).unwrap();
                // Integer inputs and unit scales keep all partial sums exactly representable.
                // SAFETY: fresh buffer, no GPU access.
                unsafe {
                    for (i, b) in w.view_mut::<u8>(bytes)[16..]
                        .chunks_exact_mut(block)
                        .enumerate()
                    {
                        for (j, v) in b.iter_mut().enumerate() {
                            *v = (i * 31 + j * 17 + i * j) as u8;
                        }
                        if block == 210 {
                            b[208..].copy_from_slice(&[0, 60]);
                        } else {
                            b[..4].copy_from_slice(&[0, 60, 0, 60]);
                        }
                    }
                }
                let kernel = gemv_kernel(dtype).unwrap();
                let (gr, threads) = gemv_shape(
                    cols,
                    gpu.width(kernel),
                    gpu.max_group(kernel).min(GEMV_THREADS),
                );
                for div in [1, k] {
                    let params = GemvParams {
                        weight_offset: 16,
                        rows: rows as u32,
                        cols: cols as u32,
                        row_bytes: row_bytes as u32,
                        tokens: n as u32,
                        has_bias: 0,
                        bias_offset: 0,
                        group_rows: gr as u32,
                        threads: threads as u32,
                        expert_stride: stride as u64,
                        x_div: div as u32,
                        indirect: 1,
                    };
                    // SAFETY: all preceding passes have completed.
                    unsafe { actual.view_mut::<f32>(rows * n) }.fill(f32::NAN);
                    let pass = gpu.pass().unwrap();
                    pass.run(
                        kernel,
                        &params,
                        &[
                            (&w, 0),
                            (&x, 0),
                            (&reference, 0),
                            (&vectors, 0),
                            (&picks, 0),
                        ],
                        Grid::Shared(
                            threads,
                            gemv_shared_bytes(gr, cols),
                            rows.div_ceil(gr),
                            n,
                            1,
                        ),
                    );
                    pass.run(
                        grouped_kernel(dtype, adaptive).unwrap(),
                        &params,
                        &[(&w, 0), (&x, 0), (&actual, 0), (&map, 0)],
                        Grid::Sized(128, rows.div_ceil(64), tiles, 1),
                    );
                    pass.finish().unwrap();
                    // SAFETY: both matrix kernels have finished.
                    let (want, got) = unsafe {
                        (
                            reference.view::<f32>(rows * n),
                            actual.view::<f32>(rows * n),
                        )
                    };
                    for (i, (a, b)) in want.iter().zip(got).enumerate() {
                        assert_eq!(a, b, "{dtype:?} divisor {div} element {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn fused_moe_matches_separate_projections_and_swiglu() {
        let gpu = Gpu::new().unwrap();
        // Two full and one partial fused tile in the feature dimension.
        // Scatter a hot expert, three tails and an empty expert across tokens.
        let (rows, cols, experts, k) = (67usize, 512usize, 5usize, 2usize);
        let counts = [51usize, 29, 13, 1, 0];
        let n = counts.iter().sum::<usize>();
        let tiles = n.div_ceil(32) + experts;
        let picks = gpu.alloc(n * 4).unwrap();
        let map = gpu.alloc((1 + n + 3 * tiles) * 4).unwrap();
        let x = prefill_data(&gpu, n / k * cols, 42);
        let outputs = || gpu.alloc(n * rows * 4).unwrap();
        let (gate, up, fused) = (outputs(), outputs(), outputs());
        // SAFETY: no GPU work has started. 17 is coprime to 94.
        let ids = unsafe { picks.view_mut::<u32>(n) };
        let mut i = 0;
        for (expert, count) in counts.into_iter().enumerate() {
            for _ in 0..count {
                ids[(17 * i) % n] = expert as u32;
                i += 1;
            }
        }
        let pass = gpu.pass().unwrap();
        pass.run(
            Kernel::MoeGroup,
            &GroupParams {
                experts: experts as u32,
                k: k as u32,
                tokens: (n / k) as u32,
                tile_width: 32,
            },
            &[(&picks, 0), (&map, 0)],
            Grid::Sized(256, 1, 1, 1),
        );
        pass.finish().unwrap();
        for (dtype, block) in [
            (Dtype::Q4_K, 144usize),
            (Dtype::Q5_K, 176),
            (Dtype::Q6_K, 210),
        ] {
            let row_bytes = 2 * block;
            let matrix = rows * row_bytes;
            // Independent offsets and padding catch accidentally reused gate addressing.
            let weights = |offset: usize, stride: usize, seed: usize| {
                let size = offset + stride * experts;
                let weights = gpu.alloc(size).unwrap();
                // SAFETY: new buffer, not shared with any pass.
                let bytes = unsafe { weights.view_mut::<u8>(size) };
                bytes.fill(0);
                for e in 0..experts {
                    let start = offset + e * stride;
                    for (r, b) in bytes[start..start + matrix]
                        .chunks_exact_mut(block)
                        .enumerate()
                    {
                        for (j, v) in b.iter_mut().enumerate() {
                            *v = (seed * (j + 1) + 13 * e + r * 19 + r * j) as u8;
                        }
                        if block == 210 {
                            b[208..].copy_from_slice(&[0, 12]);
                        } else {
                            b[..4].copy_from_slice(&[0, 16, 0, 14]);
                        }
                    }
                }
                weights
            };
            let g = weights(16, matrix, 11);
            let u = weights(32, matrix + 16, 107);
            for kernel in fused_kernel(dtype)
                .into_iter()
                .chain(paired_gate_kernel(dtype))
            {
                // SAFETY: previous passes completed. Missing output writes must fail.
                unsafe { fused.view_mut::<f32>(rows * n) }.fill(f32::NAN);
                let pass = gpu.pass().unwrap();
                for (w, y, off, stride) in [(&g, &gate, 16, matrix), (&u, &up, 32, matrix + 16)] {
                    let p = GemvParams {
                        weight_offset: off,
                        rows: rows as u32,
                        cols: cols as u32,
                        row_bytes: row_bytes as u32,
                        tokens: n as u32,
                        has_bias: 0,
                        bias_offset: 0,
                        group_rows: 64,
                        threads: 128,
                        expert_stride: stride as u64,
                        x_div: k as u32,
                        indirect: 1,
                    };
                    pass.run(
                        grouped_kernel(dtype, true).unwrap(),
                        &p,
                        &[(w, 0), (&x, 0), (y, 0), (&map, 0)],
                        Grid::Sized(128, rows.div_ceil(64), tiles, 1),
                    );
                }
                pass.run(
                    Kernel::Swiglu,
                    &((n * rows) as u32),
                    &[(&gate, 0), (&up, 0)],
                    Grid::Threads(n * rows, 1, 1),
                );
                let p = FusedParams {
                    gate_offset: 16,
                    up_offset: 32,
                    gate_stride: matrix as u64,
                    up_stride: (matrix + 16) as u64,
                    rows: rows as u32,
                    cols: cols as u32,
                    row_bytes: row_bytes as u32,
                    tokens: n as u32,
                    x_div: k as u32,
                    _pad: 0,
                };
                pass.run(
                    kernel,
                    &p,
                    &[(&g, 0), (&x, 0), (&fused, 0), (&map, 0), (&u, 0)],
                    Grid::Sized(128, rows.div_ceil(32), tiles, 1),
                );
                pass.finish().unwrap();
                // SAFETY: all buffer writes are complete.
                let (a, b) = unsafe { (gate.view::<f32>(n * rows), fused.view::<f32>(n * rows)) };
                assert!(a.iter().any(|v| v.abs() > 0.01));
                for (j, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(x, y, "{kernel:?} element {j}");
                }
            }
        }
    }

    #[test]
    fn the_routing_kernel_takes_up_to_64_experts_a_thread() {
        assert!(route_fits(0, 32).is_ok());
        assert!(route_fits(256, 32).is_ok());
        assert!(route_fits(2048, 32).is_ok());
        assert!(matches!(
            route_fits(2049, 32),
            Err(EngineError::Unsupported(m)) if m.contains("2049") && m.contains("2048")
        ));
        assert!(route_fits(1024, 16).is_ok());
        assert!(route_fits(1025, 16).is_err());
    }

    /// The plain small-batch matrix call's grid and parameters for `rows` x `cols` f32 weights.
    fn f32_gemv(gpu: &Gpu, rows: usize, cols: usize, tokens: usize) -> (GemvParams, Grid) {
        let (group_rows, threads) = gemv_shape(
            cols,
            gpu.width(Kernel::GemvF32),
            gpu.max_group(Kernel::GemvF32).min(GEMV_THREADS),
        );
        let params = GemvParams {
            weight_offset: 0,
            rows: rows as u32,
            cols: cols as u32,
            row_bytes: (cols * 4) as u32,
            tokens: tokens as u32,
            has_bias: 0,
            bias_offset: 0,
            group_rows: group_rows as u32,
            threads: threads as u32,
            expert_stride: 0,
            x_div: 1,
            indirect: 0,
        };
        let grid = Grid::Shared(
            threads,
            gemv_shared_bytes(group_rows, cols),
            rows.div_ceil(group_rows),
            tokens,
            1,
        );
        (params, grid)
    }

    /// A barrier in a concurrent section orders the GPU, not only the check: a long matrix
    /// call in one level, then a one-element activation that reads its output in the next.
    /// Without the barrier the activation starts at once and reads the output's zero.
    #[test]
    fn a_barrier_orders_the_gpu() {
        let gpu = Gpu::new().unwrap();
        let cols = GEMV_PARTS * CHUNK;
        let w = gpu.alloc(cols * 4).unwrap();
        let x = gpu.alloc(cols * 4).unwrap();
        let y = gpu.alloc(16).unwrap();
        let z = gpu.alloc(16).unwrap();
        let vectors = gpu.alloc(16).unwrap();
        let picks = gpu.alloc(16).unwrap();
        // SAFETY: fresh buffers, no kernel running.
        unsafe {
            w.view_mut::<f32>(cols).fill(1.0 / 1024.0);
            x.view_mut::<f32>(cols).fill(1.0);
        }
        let (params, grid) = f32_gemv(&gpu, 1, cols, 1);
        let want = 1.0f32 / (1.0 + (-1.0f32).exp()) * 256.0;
        for round in 0..20 {
            // SAFETY: no kernel running.
            unsafe {
                y.view_mut::<f32>(1)[0] = 0.0;
                z.view_mut::<f32>(1)[0] = 1.0;
            }
            let pass = gpu.pass().unwrap();
            pass.concurrent(|| {
                pass.run(
                    Kernel::GemvF32,
                    &params,
                    &[(&w, 0), (&x, 0), (&y, 0), (&vectors, 0), (&picks, 0)],
                    grid,
                );
                pass.barrier();
                pass.run(
                    Kernel::Swiglu,
                    &1u32,
                    &[(&z, 0), (&y, 0)],
                    Grid::Threads(1, 1, 1),
                );
                Ok(())
            })
            .unwrap();
            pass.finish().unwrap();
            // SAFETY: the pass has finished.
            let (got_y, got_z) = unsafe { (y.view::<f32>(1)[0], z.view::<f32>(1)[0]) };
            assert_eq!(got_y, 256.0, "round {round}");
            assert!((got_z - want).abs() < 1e-3, "round {round}: {got_z}");
        }
    }

    /// Which bindings a call changed: each buffer starts as `fill` (a NaN pattern in the ones
    /// expected to be written, so any value written shows).
    fn changed<P: Copy>(
        gpu: &Gpu,
        kernel: Kernel,
        params: &P,
        fill: &[Vec<u32>],
        grid: Grid,
    ) -> u16 {
        let bufs: Vec<Buf> = fill
            .iter()
            .map(|v| {
                let b = gpu.alloc(v.len() * 4).unwrap();
                // SAFETY: a fresh buffer, no kernel running.
                unsafe { b.view_mut::<u32>(v.len()) }.copy_from_slice(v);
                b
            })
            .collect();
        let bound: Vec<(&Buf, usize)> = bufs.iter().map(|b| (b, 0)).collect();
        let pass = gpu.pass().unwrap();
        pass.run(kernel, params, &bound, grid);
        pass.finish().unwrap();
        let mut mask = 0;
        for (i, (b, v)) in bufs.iter().zip(fill).enumerate() {
            // SAFETY: the pass has finished.
            if unsafe { b.view::<u32>(v.len()) } != v.as_slice() {
                mask |= 1 << i;
            }
        }
        mask
    }

    /// The write sets the concurrent sections are checked with, against what the kernels do:
    /// every binding a kernel declares written changes, and every other stays bit-identical.
    #[test]
    fn kernels_change_only_the_buffers_they_declare() {
        let gpu = Gpu::new().unwrap();
        let canary = |n: usize| vec![0xFFFF_FFFFu32; n];
        let floats = |n: usize, seed: u32| -> Vec<u32> {
            (0..n)
                .map(|i| (((i as u32 * 7 + seed * 13) % 29) as f32 / 16.0 - 0.9).to_bits())
                .collect()
        };
        let check = |kernel: Kernel, got: u16| {
            assert_eq!(Some(got), kernel.writes(), "{kernel:?}");
        };
        // swiglu: [gate, up].
        let n = 1000;
        let got = changed(
            &gpu,
            Kernel::Swiglu,
            &(n as u32),
            &[floats(n, 1), floats(n, 2)],
            Grid::Threads(n, 1, 1),
        );
        check(Kernel::Swiglu, got);
        // moe_route: [probs, picks, pick_weights], 3 tokens of 40 experts, 4 picked.
        let (tokens, experts, k) = (3usize, 40usize, 4usize);
        let route = MoeParams {
            experts: experts as u32,
            k: k as u32,
            tokens: tokens as u32,
            hidden: 0,
            normalize: 1,
            scale: 1.0,
            has_shared: 0,
            shared_gate_offset: 0,
        };
        let got = changed(
            &gpu,
            Kernel::MoeRoute,
            &route,
            &[
                floats(tokens * experts, 3),
                canary(tokens * k),
                canary(tokens * k),
            ],
            Grid::Groups(tokens, 1, 1),
        );
        check(Kernel::MoeRoute, got);
        // moe_shared_gate: [x, vectors, gates], 3 tokens of 96.
        let hidden = 96;
        let gate = MoeParams {
            experts: 0,
            k: 0,
            tokens: tokens as u32,
            hidden: hidden as u32,
            normalize: 0,
            scale: 1.0,
            has_shared: 1,
            shared_gate_offset: 0,
        };
        let got = changed(
            &gpu,
            Kernel::MoeSharedGate,
            &gate,
            &[
                floats(tokens * hidden, 4),
                floats(hidden, 5),
                canary(tokens),
            ],
            Grid::Groups(tokens, 1, 1),
        );
        check(Kernel::MoeSharedGate, got);
        // The matrix calls: [weights, x, y, vectors, picks].
        let (rows, cols) = (70usize, 200usize);
        let matrix = |tokens: usize| {
            [
                floats(rows * cols * 4, 6),
                floats(tokens * cols, 7),
                canary(tokens * rows),
                floats(64, 8),
                vec![1u32, 3, 0, 2, 1, 0, 3, 2],
            ]
        };
        let (plain, grid) = f32_gemv(&gpu, rows, cols, 3);
        let got = changed(&gpu, Kernel::GemvF32, &plain, &matrix(3), grid);
        check(Kernel::GemvF32, got);
        // As the chosen experts' calls make it: four matrices, rows picked per output row.
        let experts_call = GemvParams {
            expert_stride: (rows * cols * 4) as u64,
            x_div: 2,
            indirect: 1,
            ..plain
        };
        let (_, grid) = f32_gemv(&gpu, rows, cols, 6);
        let got = changed(&gpu, Kernel::GemvF32, &experts_call, &matrix(6), grid);
        check(Kernel::GemvF32, got);
        // The tile kernel, for more tokens than the small-batch kernels take.
        let t = GEMV_TOKENS + 8;
        let tile = GemvParams {
            tokens: t as u32,
            group_rows: GEMM_ROWS as u32,
            threads: TILE_THREADS as u32,
            ..plain
        };
        let grid = Grid::Sized(
            TILE_THREADS,
            rows.div_ceil(GEMM_ROWS),
            t.div_ceil(GEMM_TOKENS),
            1,
        );
        let got = changed(&gpu, Kernel::GemmF32, &tile, &matrix(t)[..4], grid);
        check(Kernel::GemmF32, got & 0b1111);
    }

    /// Scores for one token of `experts`, of kind `kind` (see the match).
    fn route_scores(kind: usize, experts: usize, state: &mut u64) -> Vec<f32> {
        let mut next = || {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            (*state >> 32) as u32
        };
        let unit = |b: u32| b as f32 / u32::MAX as f32;
        let at = next() as usize % experts;
        (0..experts)
            .map(|e| {
                let b = next();
                match kind {
                    // Spread scores, as a router gives.
                    0 => (unit(b) - 0.5) * 8.0,
                    // All the same: the tie rule alone chooses.
                    1 => 0.5,
                    // A few values, so many ties.
                    2 => ((unit(b) - 0.5) * 4.0).round(),
                    // One NaN: every probability is a NaN.
                    3 if e == at => f32::NAN,
                    3 => unit(b),
                    // All NaNs, all minus infinity (then every probability is a NaN too).
                    4 => f32::NAN,
                    5 => f32::NEG_INFINITY,
                    // One infinity.
                    6 if e == at => f32::INFINITY,
                    6 => unit(b),
                    // Zeros of both signs.
                    7 => {
                        if b % 2 == 0 {
                            0.0
                        } else {
                            -0.0
                        }
                    }
                    // One large score, the rest 110 to 120 below it: their probabilities
                    // are 0 (exp gives 0 below about -103.3), so the picks after the first
                    // are ties.
                    8 if e == at => 100.0,
                    8 => -10.0 - unit(b) * 10.0,
                    // One score of 0, the rest 80 to 95 below it, across the smallest normal
                    // float (exp(-87.3)): those above it stay, those below it come out as 0
                    // on Apple GPUs (measured on an M-series GPU, 2026-12-15).
                    9 if e == at => 0.0,
                    9 => -80.0 - unit(b) * 15.0,
                    // Any bit pattern.
                    _ => f32::from_bits(b),
                }
            })
            .collect()
    }

    /// The SIMD-group `moe_route` (stage 8) against the one-thread kernel it replaced
    /// (`moe_route_serial.metal`): the probabilities, picks and weights, bit for bit, over
    /// expert counts below, at and above a SIMD group and up to the most it takes, and scores
    /// with ties, NaNs, infinities, zeros of both signs and probabilities that underflow to 0.
    #[test]
    fn the_simd_group_route_gives_the_bits_of_the_one_thread_route() {
        let simd = Gpu::new().unwrap();
        let serial = Gpu::with_source(
            &(SHADER_SOURCE.replace("kernel void moe_route(", "kernel void moe_route_simd(")
                + include_str!("moe_route_serial.metal")),
        )
        .unwrap();
        let width = simd.width(Kernel::MoeRoute);
        const TOKENS: usize = 23;
        const KINDS: usize = 11;
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut cases = 0;
        for experts in [1, 7, width, width + 1, 60, 128, 256, 257, 64 * width] {
            for k in [1, experts.min(8), experts.min(64)] {
                for (normalize, scale) in [(0u32, 1.0f32), (1, 1.0), (1, 2.5), (0, 0.75)] {
                    let input: Vec<f32> = (0..TOKENS)
                        .flat_map(|t| route_scores((t + cases) % KINDS, experts, &mut state))
                        .collect();
                    let params = MoeParams {
                        experts: experts as u32,
                        k: k as u32,
                        tokens: TOKENS as u32,
                        hidden: 0,
                        normalize,
                        scale,
                        has_shared: 0,
                        shared_gate_offset: 0,
                    };
                    let run = |gpu: &Gpu, grid: Grid| {
                        let probs = gpu.alloc(input.len() * 4).unwrap();
                        let picks = gpu.alloc(TOKENS * k * 4).unwrap();
                        let weights = gpu.alloc(TOKENS * k * 4).unwrap();
                        // SAFETY: a fresh buffer, no kernel running.
                        unsafe { probs.view_mut::<f32>(input.len()) }.copy_from_slice(&input);
                        let pass = gpu.pass().unwrap();
                        pass.run(
                            Kernel::MoeRoute,
                            &params,
                            &[(&probs, 0), (&picks, 0), (&weights, 0)],
                            grid,
                        );
                        pass.finish().unwrap();
                        // SAFETY: the pass has finished.
                        unsafe {
                            (
                                probs.view::<u32>(input.len()).to_vec(),
                                picks.view::<u32>(TOKENS * k).to_vec(),
                                weights.view::<u32>(TOKENS * k).to_vec(),
                            )
                        }
                    };
                    let want = run(&serial, Grid::Threads(TOKENS, 1, 1));
                    let got = run(&simd, Grid::Groups(TOKENS, 1, 1));
                    let what = format!("{experts} experts, k {k}, normalize {normalize}");
                    assert_eq!(got.0, want.0, "probabilities: {what}");
                    assert_eq!(got.1, want.1, "picks: {what}");
                    assert_eq!(got.2, want.2, "weights: {what}");
                    // The picks are k different experts, in increasing order.
                    for row in got.1.chunks(k) {
                        assert!(row.windows(2).all(|w| w[0] < w[1]), "{what}: {row:?}");
                        assert!(row.iter().all(|&e| (e as usize) < experts), "{what}");
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 9 * 3 * 4);
    }

    /// The SIMD-group `moe_shared_gate` (stage 8) against the one-thread kernel it replaced
    /// (`moe_shared_gate_serial.metal`): the gates, bit for bit, over widths below, at and
    /// above a SIMD group, a block of 16 and a chunk, and a gate vector away from the start of
    /// its buffer. Most tokens give gates the order of the sum changes (checked on the host
    /// below): spread values, products that cancel, and spread values mixed with subnormals or
    /// zeros of both signs. The others check the special values: a NaN, an infinity, any bit
    /// pattern, and a gate that saturates.
    #[test]
    fn the_simd_group_shared_gate_gives_the_bits_of_the_one_thread_gate() {
        let simd = Gpu::new().unwrap();
        let serial = Gpu::with_source(
            &(SHADER_SOURCE.replace(
                "kernel void moe_shared_gate(",
                "kernel void moe_shared_gate_simd(",
            ) + include_str!("moe_shared_gate_serial.metal")),
        )
        .unwrap();
        let width = simd.width(Kernel::MoeSharedGate);
        const TOKENS: usize = 23;
        const OFFSET: usize = 13;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u32
        };
        let mut cases = 0;
        for hidden in [1, 7, 16, width, width + 1, 100, 1000, 1024, 2048, 4101] {
            // The gate vector: spread values, after OFFSET floats of something else.
            let vectors: Vec<f32> = (0..OFFSET + hidden)
                .map(|_| (next() as f32 / u32::MAX as f32 - 0.5) * 2.0)
                .collect();
            let g = &vectors[OFFSET..];
            let x: Vec<f32> = (0..TOKENS)
                .flat_map(|t| {
                    let at = next() as usize % hidden;
                    (0..hidden)
                        .map(|i| {
                            let b = next();
                            let unit = b as f32 / u32::MAX as f32;
                            let spread = (unit - 0.5) * 0.5;
                            match t % 8 {
                                // Products of about +1e4 and -1e4 in turn, which cancel to
                                // their rounding errors: those depend on the order. A last
                                // column without a partner is spread.
                                1 if i % 2 == 0 && i + 1 < hidden => 1e4 / g[i],
                                1 if i % 2 == 1 => -1e4 / g[i] + spread,
                                2 if i == at => f32::NAN,
                                3 if i == at => f32::INFINITY,
                                4 if i % 3 == 0 => f32::MIN_POSITIVE * unit,
                                5 if i % 2 == 0 => {
                                    if b % 2 == 0 {
                                        0.0
                                    } else {
                                        -0.0
                                    }
                                }
                                // Any bit pattern.
                                6 => f32::from_bits(b),
                                // A gate past where sigmoid saturates.
                                7 => (50.0 + unit) * g[i].signum(),
                                _ => spread,
                            }
                        })
                        .collect::<Vec<f32>>()
                })
                .collect();
            // On the host, with the GPU's fma: the order-sensitive tokens give another sum in
            // the reverse order, so a kernel that adds in any other order is likely seen.
            let chain = |row: &[f32], reverse: bool| {
                let mut dot = 0.0f32;
                for j in 0..hidden {
                    let i = if reverse { hidden - 1 - j } else { j };
                    dot = g[i].mul_add(row[i], dot);
                }
                dot
            };
            if hidden >= 100 {
                let row = &x[hidden..2 * hidden];
                assert_ne!(chain(row, false), chain(row, true), "{hidden}: cancelling");
            }
            let params = MoeParams {
                experts: 0,
                k: 0,
                tokens: TOKENS as u32,
                hidden: hidden as u32,
                normalize: 0,
                scale: 1.0,
                has_shared: 1,
                shared_gate_offset: OFFSET as u32,
            };
            let run = |gpu: &Gpu, grid: Grid| {
                let xs = gpu.alloc(x.len() * 4).unwrap();
                let vs = gpu.alloc(vectors.len() * 4).unwrap();
                let gates = gpu.alloc(TOKENS * 4).unwrap();
                // SAFETY: fresh buffers, no kernel running.
                unsafe {
                    xs.view_mut::<f32>(x.len()).copy_from_slice(&x);
                    vs.view_mut::<f32>(vectors.len()).copy_from_slice(&vectors);
                }
                let pass = gpu.pass().unwrap();
                pass.run(
                    Kernel::MoeSharedGate,
                    &params,
                    &[(&xs, 0), (&vs, 0), (&gates, 0)],
                    grid,
                );
                pass.finish().unwrap();
                // SAFETY: the pass has finished.
                unsafe { gates.view::<u32>(TOKENS).to_vec() }
            };
            let want = run(&serial, Grid::Threads(TOKENS, 1, 1));
            let got = run(&simd, Grid::Groups(TOKENS, 1, 1));
            assert_eq!(got, want, "{hidden} columns");
            // The cases reach what they are for: a NaN gate, a saturated gate of 1, and the
            // order-sensitive tokens strictly between 0 and 1, away from 0.5 (with one column
            // a subnormal or zero token is that value alone, so its gate is 0.5).
            let gates: Vec<f32> = got.iter().map(|&b| f32::from_bits(b)).collect();
            assert!(gates[2].is_nan(), "{hidden}: {gates:?}");
            assert_eq!(gates[7], 1.0, "{hidden}: {gates:?}");
            for t in [0, 1, 4, 5, 8, 9, 12, 13]
                .into_iter()
                .filter(|_| hidden > 1)
            {
                let gate = gates[t];
                assert!(
                    gate > 0.0 && gate < 1.0 && gate != 0.5,
                    "{hidden}, token {t}: {gate}"
                );
            }
            cases += 1;
        }
        assert_eq!(cases, 10);
    }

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

    #[test]
    fn weight_spans_cover_the_matrices_in_whole_pages_and_skip_wide_gaps() {
        const P: usize = 16384;
        let mapped = |part: u32| [100 * P, 10 * P][part as usize];
        // Two matrices a few bytes apart share a span; a gap wider than `gap` splits them;
        // edges widen to pages; input order does not matter.
        let ranges = vec![
            (0, 50 * P + 10, 60 * P),
            (0, 100, 5 * P + 3),
            (0, 5 * P + 40, 8 * P),
        ];
        assert_eq!(
            weight_spans(ranges, P, 4 * P, mapped),
            vec![(0, 0, 8 * P), (0, 50 * P, 60 * P)]
        );
        // Within `gap` of each other they join, the bytes between included.
        let ranges = vec![(0, 0, P), (0, 4 * P, 5 * P)];
        assert_eq!(weight_spans(ranges, P, 3 * P, mapped), vec![(0, 0, 5 * P)]);
        let ranges = vec![(0, 0, P), (0, 4 * P + 1, 5 * P)];
        assert_eq!(
            weight_spans(ranges, P, 2 * P, mapped),
            vec![(0, 0, P), (0, 4 * P, 5 * P)]
        );
        // Files never share a span, and a span stops at what is mapped.
        let ranges = vec![(1, 9 * P + 1, 10 * P - 5), (0, 99 * P, 100 * P)];
        assert_eq!(
            weight_spans(ranges, P, usize::MAX, mapped),
            vec![(0, 99 * P, 100 * P), (1, 9 * P, 10 * P)]
        );
        // A range whose last page would pass the mapped length stops at it. The loaders
        // refuse a tensor past the end of its file, so no real matrix gets here; the guard
        // keeps a buffer inside the mapping all the same.
        let ranges = vec![(1, 9 * P, 10 * P + 1)];
        assert_eq!(weight_spans(ranges, P, 0, mapped), vec![(1, 9 * P, 10 * P)]);
        // A matrix inside another's span changes nothing.
        let ranges = vec![(0, 0, 10 * P), (0, 2 * P, 3 * P)];
        assert_eq!(weight_spans(ranges, P, 0, mapped), vec![(0, 0, 10 * P)]);
    }
}
