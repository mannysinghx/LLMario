//! The Vulkan backend: any GPU with a Vulkan 1.3 driver (Linux, Windows; macOS through
//! MoltenVK).
//!
//! The forward pass is the CPU reference's ([`crate::cpu`]), step for step, with each step a
//! kernel from `shaders/vulkan`, the same steps as the Metal backend's. The kernels are GLSL
//! compiled to SPIR-V ahead of time (`scripts/build-shaders.sh`; the `.spv` files are part of
//! the source tree and the local CI checks that they are what the sources compile to). A
//! kernel the driver refuses is [`EngineError::ShaderCompile`]. The kernels need no optional
//! device feature: weights and the KV pool are read as 32-bit words, work groups share their
//! partial results through shared memory and barriers (no subgroup operations), and half
//! floats are converted in integer arithmetic unless the device's own conversion is exact for
//! every one of the 65,536 halves, which is checked when the kernels are built.
//!
//! # A token's result does not depend on the batch
//!
//! As on Metal, a token's logits are the same, bit for bit, whatever else is in the batch:
//!
//! - Attention is computed a segment of 64 positions at a time (`paged_attention_v2`), and the
//!   segments of each head are then brought to their common maximum and added in order
//!   (`paged_attention_combine`). A token's sums depend on its own context only. The buffer
//!   of segment results holds a fixed number of (token, segment) pairs; a batch whose
//!   segments do not all fit it is computed some tokens at a time.
//! - The norm adds a token's squares in an order the hidden size and the device decide.
//! - The two families of matrix kernels (`fused_dequant_gemv_*` for a few tokens,
//!   `fused_dequant_gemm_*` for many) sum a row in the same order, a chunk of 64 columns at a
//!   time, so it does not matter which of them a batch's size picks. A step of a sum is one
//!   fused multiply-add where the device's `fma()` is one (Vulkan lets it be a product and a
//!   sum; the backend tries 4,096 cases on floats and on vectors when it starts), and
//!   otherwise a product and a sum each rounded on its own (`precise` in the shaders: a
//!   driver is otherwise free to fuse them in one kernel and not in the other). MoltenVK
//!   runs the second three times slower than the first.
//!
//! The sizes of the work groups are chosen when the kernels are built, through a
//! specialization constant: as many invocations as the device allows, up to 1,024, for the
//! small-batch matrix kernels and the norm; one for each element of a head for the combine
//! kernel. The tile kernels need 128 invocations and the largest kernel 16 KiB of shared
//! memory, both of which Vulkan requires of every device.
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
//! # Order
//!
//! Vulkan runs the commands of a command buffer in no promised order unless a barrier lies
//! between them. A batch records one only where it is needed: before a command that writes
//! a buffer an earlier command used, or reads one an earlier command wrote, counting from
//! the last barrier (which kernel writes which buffer is read from its SPIR-V). The three
//! projections of a layer's attention input, for one, read the same buffer and write three,
//! and have no barrier between them: eleven barriers a layer, not the fifteen that one after
//! every call would be, which matters where a barrier costs more than a kernel call
//! (MoltenVK). A batch also opens with a barrier, after which block copies submitted
//! earlier on the same queue have been made, and closes with the one that makes its results
//! visible to the host.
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
//! No device with a transfer-only queue has run this code: the choice of queues is tested on
//! the queue families such devices report, and the copies themselves on devices where they
//! share a queue or have a second general one.

mod gpu;
mod pool;

#[doc(hidden)]
pub use gpu::Recorded;
pub use gpu::TransferQueue;
pub use pool::VulkanKvStore;

use crate::batch::check_batch;
use crate::dequant::dequantize_row;
use crate::kv::{KvDtype, KvLayout};
use crate::model::{
    Connect, FeedForward, Head, Matrix, Mixer, ModelWeights, Residual, RopePairing,
};
use crate::rope::rope_table;
use crate::segments::{PARTIAL_SLOTS_PER_TOKEN, SEGMENT, attention_call};
use crate::{BackendOptions, BufferHandle, ComputeBackend, FenceId, argmax};
use ash::vk;
use engine_core::{EngineError, Result};
use engine_proto::{ExecutionBatch, ExecutionResult};
use engine_weights::Dtype;
use gpu::{Buf, Core, Gpu, Grid, Kernel, MOST_THREADS, Pass, Place, Threads, Which, fault};
use pool::PoolShared;
use std::sync::Arc;
use std::time::Instant;

const NAME: &str = "vulkan";

/// Bytes of weights copied to the device per copy command.
const UPLOAD_CHUNK: usize = 16 << 20;

/// Bytes a matrix's buffer has beyond the matrix: the decoders load a word from any byte of
/// it (`ld_word` in `shaders/vulkan/dequant.glsl`), which reads the word after as well.
const WEIGHT_SLACK: usize = 8;

/// The tile of `fused_dequant_gemm`: rows by tokens (`GEMM_ROWS`, `GEMM_TOKENS` in the shader).
const GEMM_ROWS: usize = 64;
const GEMM_TOKENS: usize = 32;

/// The most tokens the small-batch kernels are used for; a larger batch goes to
/// `fused_dequant_gemm`. The number the Metal backend measured: the kernels are the same.
const GEMV_TOKENS: usize = 24;

/// Chunk sums a work group of the small-batch kernels has room for (`GEMV_PARTS` in the
/// shader), and the columns of a chunk (`CHUNK`).
const GEMV_PARTS: usize = 4096;
const CHUNK: usize = 64;

/// The rows one work group of a small-batch kernel computes, for a matrix of `cols` columns
/// and work groups of `threads` invocations. 0: a row is too long for the kernel.
///
/// A unit of the kernel's work is one row by one chunk of columns, and an invocation takes
/// the units `i, i + threads, ...`: as many rows as give every invocation at most one unit,
/// or one row, whose chunks the invocations take in turns, if it has more chunks than that.
fn gemv_rows(cols: usize, threads: usize) -> usize {
    let chunks = cols.div_ceil(CHUNK).max(1);
    if chunks > GEMV_PARTS {
        return 0;
    }
    (threads / chunks).clamp(1, GEMV_PARTS / chunks)
}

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
    /// `fused_dequant_gemv`: rows of one work group.
    group_rows: u32,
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
    /// Tokens of this call, the first of them `first_token` of the batch.
    tokens: u32,
    scale: f32,
    first_token: u32,
    /// Segments a token has room for in the partial buffer.
    segs: u32,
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
const _: () = assert!(size_of::<GemvParams>() == 28);
const _: () = assert!(size_of::<AttnParams>() == 52);
const _: () = assert!(size_of::<KvStoreParams>() == 32);
const _: () = assert!(size_of::<SwigluParams>() == 8);

/// Kernel calls of one layer besides the two of each attention call, and of the logits after
/// the last layer.
const CALLS_PER_LAYER: usize = 13;
const CALLS_AFTER_LAYERS: usize = 2;

/// The most attention calls a layer can need: a call takes as many tokens as the partial
/// buffer's `slots` hold the segments of, and a token has at most `most_segs`.
fn most_attention_calls(tokens: usize, slots: usize, most_segs: usize) -> usize {
    tokens.div_ceil((slots / most_segs.max(1)).max(1))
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
        Dtype::Q6_K => Kernel::GemvQ6K,
        other => {
            return Err(EngineError::Unsupported(format!(
                "the Vulkan backend has no kernel for weight format {other}"
            )));
        }
    })
}

/// The tile kernel of a format that has a small-batch kernel.
fn gemm_kernel(dtype: Dtype) -> Result<Kernel> {
    Ok(match gemv_kernel(dtype)? {
        Kernel::GemvF32 => Kernel::GemmF32,
        Kernel::GemvF16 => Kernel::GemmF16,
        Kernel::GemvBf16 => Kernel::GemmBf16,
        Kernel::GemvQ4_0 => Kernel::GemmQ4_0,
        Kernel::GemvQ5_0 => Kernel::GemmQ5_0,
        Kernel::GemvQ8_0 => Kernel::GemmQ8_0,
        Kernel::GemvQ4K => Kernel::GemmQ4K,
        Kernel::GemvQ6K => Kernel::GemmQ6K,
        other => {
            return Err(fault(format!("{other:?} is not a matrix kernel")));
        }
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
    },
}

enum FfnVectors {
    SwiGlu,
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
    /// Per (token, head, segment): the segment's maximum score, sum of weights and weighted
    /// values (`paged_attention_v2` writes them, `paged_attention_combine` reads them).
    partial: Buf,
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
    /// (Token, segment) pairs `partial` has room for.
    partial_slots: usize,
    /// The work groups the kernels were built with.
    threads: Threads,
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

// How many loop rounds one invocation of each kernel makes, at most, for a driver that ends
// loops early. The counts are of the kernels as they are written: a loop that goes round n
// times counts n + 1, the last being the round that ends it. That is how Mesa 22.3's llvmpipe
// counted the kernels before these: its 65,535 rounds ran out exactly where such a count of
// the old attention kernel said, at a context of 1,236 tokens with heads of 16 elements. A
// driver that unrolls a loop counts fewer.

/// `paged_attention_combine` for a token that attends over `context` tokens, in work groups of
/// `threads`: the only kernel whose loops grow with the context. The loop over the
/// invocation's share of the segments, the loop over the invocations' maxima, and for each
/// strip of 8 segments a round of the strip loop and the loop over the strip.
fn combine_loop_rounds(context: u64, threads: u64) -> u64 {
    let segs = context.div_ceil(u64::from(SEGMENT));
    (segs.div_ceil(threads) + 1) + (threads + 1) + segs.div_ceil(8) * (1 + 8 + 1) + 1
}

/// `paged_attention_v2` with heads of `head_dim` elements: an invocation scores two positions
/// (the key product in blocks of 8 fours, then the fours left over), goes over the 32
/// invocations' maxima and their sums, makes its two weights, and sums 64 positions for each
/// of its pairs of elements.
fn attention_loop_rounds(head_dim: u64) -> u64 {
    let quads = head_dim / 4;
    let score = (quads / 8) * (1 + 8 + 1) + 1 + quads % 8 + 1;
    let pairs = (head_dim / 2).div_ceil(32);
    2 * (1 + score) + 1 + 2 * (32 + 1) + (2 + 1) + pairs * (1 + 64 + 1) + 1
}

/// `fused_dequant_gemm_*` for rows of `cols` columns. For each 32 columns: sixteen weights
/// decoded or zeroed, stored, eight activations copied, and the eight fours of columns added
/// to four tokens each; twice a chunk; then the invocation's 4 rows by 4 tokens written.
fn tile_loop_rounds(cols: u64) -> u64 {
    let chunks = cols.div_ceil(CHUNK as u64).max(1);
    let columns_32 = 1 + 17 + 17 + 9 + (8 * (1 + 4 + 1) + 1);
    chunks * (1 + 2 * columns_32 + 1) + 1 + (4 * (1 + 4 + 1) + 1)
}

/// `fused_dequant_gemv_*` for rows of `cols` columns, `group_rows` of them to a work group of
/// `threads`. For each of the invocation's units: two 32s of columns, each decoded (32 rounds
/// at most) and summed; then the row's chunks added.
fn small_batch_loop_rounds(cols: u64, group_rows: u64, threads: u64) -> u64 {
    let chunks = cols.div_ceil(CHUNK as u64).max(1);
    let unit = 1 + 2 * (1 + 33 + 33) + 1;
    (group_rows * chunks).div_ceil(threads) * unit + 1 + (chunks + 1)
}

/// `fused_rmsnorm_residual` for `hidden` elements in work groups of `threads`: the
/// invocation's elements twice, 32 sums, and the sums of those.
fn norm_loop_rounds(hidden: u64, threads: u64) -> u64 {
    2 * (hidden.div_ceil(threads) + 1) + (32 + 1) + (threads / 32 + 1)
}

impl LoopLimit {
    /// What `rounds` allow where the combine kernel runs in work groups of `threads`: the
    /// longest context whose attention needs fewer rounds than the device gives.
    fn new(rounds: u32, threads: u32) -> LoopLimit {
        let fits = |context: u32| {
            combine_loop_rounds(u64::from(context), u64::from(threads)) < u64::from(rounds)
        };
        // The longest context that fits: the count never falls as the context grows.
        let (mut fitting, mut beyond) = (0u32, u32::MAX);
        if fits(beyond) {
            fitting = beyond;
        }
        while beyond - fitting > 1 && fitting != u32::MAX {
            let middle = fitting + (beyond - fitting) / 2;
            if fits(middle) {
                fitting = middle;
            } else {
                beyond = middle;
            }
        }
        LoopLimit {
            rounds,
            context: if fits(fitting) { fitting } else { 0 },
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
        VulkanBackend::with_small_workgroups(weights, opts, MOST_THREADS)
    }

    /// As [`VulkanBackend::new`], with the work groups of the small-batch matrix kernels held
    /// to `most_threads` invocations (in whole 32s, and at least one). For tests: a row with
    /// more chunks of columns than a work group has invocations is computed by the
    /// invocations in turns, and at 1,024 invocations no real model has such a row.
    #[doc(hidden)]
    pub fn with_small_workgroups(
        weights: Arc<ModelWeights>,
        opts: BackendOptions,
        most_threads: u32,
    ) -> Result<VulkanBackend> {
        let cfg = weights.config();
        if let Some(what) = weights.cpu_only() {
            return Err(EngineError::Unsupported(format!(
                "the model has {what}, which only the CPU backend runs so far; the Vulkan \
                 kernels for it are stage 7 of docs/MODEL_SUPPORT_PLAN.md"
            )));
        }
        opts.validate(cfg.max_position_embeddings)?;
        let layout = KvLayout::for_model(cfg, opts.block_tokens, opts.kv_dtype)?;
        for m in weights.matrices() {
            gemm_kernel(m.dtype)?;
        }
        let core = Core::open()?;
        let most = core.most_threads(MOST_THREADS);
        // One invocation of the combine kernel for each element of a head.
        let combine = cfg.head_dim().div_ceil(32) * 32;
        if combine > most {
            return Err(EngineError::Unsupported(format!(
                "attention heads of {} elements; `{}` runs work groups of at most {most} \
                 invocations, and the Vulkan attention kernels give every element one",
                cfg.head_dim(),
                core.name()
            )));
        }
        let threads = Threads {
            matrix: core.most_threads(most_threads),
            norm: most,
            combine,
        };
        let t = opts.max_batch_tokens;
        let most_segs = opts.max_context.div_ceil(SEGMENT as usize);
        let partial_slots = (t * PARTIAL_SLOTS_PER_TOKEN).max(most_segs);
        let calls = cfg.num_layers as usize
            * (CALLS_PER_LAYER + 2 * most_attention_calls(t, partial_slots, most_segs))
            + CALLS_AFTER_LAYERS;
        let calls = u32::try_from(calls).map_err(|_| {
            EngineError::Config(format!(
                "batches of {t} tokens over contexts of {} would need {calls} kernel calls",
                opts.max_context
            ))
        })?;
        let gpu = Gpu::new(core.clone(), calls, threads)?;
        let loop_limit = match gpu.loop_budget()? {
            None => None,
            Some(rounds) => {
                // The kernels whose loops do not grow with the context: the longest of them.
                let matrices = weights.matrices().map(|m| {
                    let cols = m.cols as u64;
                    let rows = gemv_rows(m.cols, threads.matrix as usize) as u64;
                    let small = match rows {
                        0 => 0,
                        rows => small_batch_loop_rounds(cols, rows, u64::from(threads.matrix)),
                    };
                    tile_loop_rounds(cols).max(small)
                });
                let needs = matrices
                    .chain([
                        attention_loop_rounds(u64::from(cfg.head_dim())),
                        norm_loop_rounds(u64::from(cfg.hidden_size), u64::from(threads.norm)),
                    ])
                    .max()
                    .unwrap_or(0);
                if needs >= u64::from(rounds) {
                    return Err(fault(format!(
                        "the driver of `{}` ends a kernel's loops after {rounds} rounds; this \
                         model's kernels need up to {needs}",
                        core.name()
                    )));
                }
                let limit = LoopLimit::new(rounds, threads.combine);
                if (limit.context as usize) < opts.max_context {
                    tracing::warn!(
                        device = core.name(),
                        rounds,
                        longest_context = limit.context,
                        "the Vulkan driver ends a kernel's loops early: contexts longer than \
                         {} tokens are refused, not computed wrongly",
                        limit.context
                    );
                } else {
                    tracing::info!(
                        device = core.name(),
                        rounds,
                        "the Vulkan driver ends a kernel's loops early; this model's kernels \
                         need {needs} rounds at most, and its longest context fits too"
                    );
                }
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
            let buf = core.alloc(bytes.len() + WEIGHT_SLACK, Place::Device, false, "weights")?;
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
        let heads = cfg.num_attention_heads as usize;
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
                        "{}, which the Vulkan backend does not run yet",
                        weights.cpu_only().unwrap_or("this model")
                    )));
                }
            };
            let ffn_in = match &layer.ffn_in {
                Connect::Norm(w) => ConnectVectors::Norm(put(w)?),
                // Refused above (`cpu_only`); named again here, never reached.
                Connect::Hyper(_) => {
                    return Err(EngineError::Unsupported(format!(
                        "{}, which the Vulkan backend does not run yet",
                        weights.cpu_only().unwrap_or("this model")
                    )));
                }
            };
            let (mixer, ffn) = match (&layer.mixer, &layer.ffn) {
                (Mixer::Attention(a), FeedForward::SwiGlu(_)) => {
                    let mixer = MixerVectors::Attention {
                        q_bias: bias(&mut put, &a.q_bias)?,
                        k_bias: bias(&mut put, &a.k_bias)?,
                        v_bias: bias(&mut put, &a.v_bias)?,
                        o_bias: bias(&mut put, &a.o_bias)?,
                    };
                    (mixer, FfnVectors::SwiGlu)
                }
                (Mixer::DeltaNet(_) | Mixer::Kimi(_), _) => {
                    return Err(EngineError::Unsupported(format!(
                        "{}, which the Vulkan backend does not run yet",
                        weights.cpu_only().unwrap_or("this model")
                    )));
                }
                (_, FeedForward::Moe(_)) => {
                    return Err(EngineError::Unsupported(
                        "a mixture of experts, which the Vulkan backend does not run yet"
                            .to_owned(),
                    ));
                }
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
                    "{}, which the Vulkan backend does not run yet",
                    weights.cpu_only().unwrap_or("this model")
                )));
            }
        };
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
            partial: device(
                partial_slots * heads * (cfg.head_dim() as usize + 2),
                "attention segments",
            )?,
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
            partial_slots,
            threads,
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

    /// Keeps a record of the commands of the batches from here on, with the buffers each
    /// uses and whether a barrier was recorded before it, or stops keeping it. For the tests
    /// of where barriers lie: keeping the record allocates for every command.
    #[doc(hidden)]
    pub fn trace_commands(&self, on: bool) {
        self.gpu.trace(on);
    }

    /// The commands recorded since [`trace_commands`](Self::trace_commands) or the last call
    /// of this.
    #[doc(hidden)]
    pub fn take_commands(&self) -> Vec<Recorded> {
        self.gpu.take_trace()
    }

    /// Whether the matrix kernels sum with fused multiply-adds: they do where the device's
    /// `fma()` was one, on floats and on vectors, for every case tried when the backend
    /// started, and round every product and every sum otherwise (which is logged as a
    /// warning). Either way the kernels for small and for large batches give the same bits.
    pub fn sums_are_fused(&self) -> bool {
        self.gpu.fused()
    }

    /// The loop rounds the driver gives one invocation of a kernel, over all its loops
    /// together, if it ends loops early (Mesa 22's llvmpipe: 65,535). A model one of whose
    /// kernels would need more is refused when the backend is built: rows of more than some
    /// 22,000 columns, on that driver.
    pub fn loop_rounds(&self) -> Option<u32> {
        self.loop_limit.map(|limit| limit.rounds)
    }

    /// The device's name, as its driver reports it.
    pub fn device_name(&self) -> &str {
        self.gpu.core.name()
    }

    /// Whether the kernels leave half floats to the device: they do where its conversion was
    /// exact for every half when the backend started, and convert in integer arithmetic
    /// otherwise (which gives the same floats, more slowly, and is logged as a warning).
    pub fn converts_halves_on_device(&self) -> bool {
        self.gpu.native_half()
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
        // A few tokens go to the small-batch kernel, unless its rows are too long for it or
        // the matrix would be more work groups than the device runs at once: the tile kernel
        // gives the same bits.
        let group_rows = gemv_rows(m.cols, self.threads.matrix as usize);
        let few = tokens <= GEMV_TOKENS
            && group_rows > 0
            && m.rows.div_ceil(group_rows) <= self.gpu.core.max_groups[0] as usize;
        let (kernel, grid) = if few {
            (
                gemv_kernel(m.dtype)?,
                Grid::Groups([m.rows.div_ceil(group_rows), tokens, 1]),
            )
        } else {
            (
                gemm_kernel(m.dtype)?,
                Grid::Groups([m.rows.div_ceil(GEMM_ROWS), tokens.div_ceil(GEMM_TOKENS), 1]),
            )
        };
        let params = GemvParams {
            rows: m.rows as u32,
            cols: m.cols as u32,
            row_bytes: m.row_bytes as u32,
            tokens: tokens as u32,
            has_bias: u32::from(bias.is_some()),
            bias_offset: bias.unwrap_or(0),
            group_rows: group_rows as u32,
        };
        pass.run(
            kernel,
            &params,
            &[self.matrix(m)?, x, y, &self.bufs.vectors],
            grid,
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
                Grid::Groups([count, 1, 1]),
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
                Grid::Threads([head_dim as usize / 2, heads as usize, t]),
            )
        };

        // One residual stream: a block leaves its output in `proj`, and the next norm (the
        // next block's connection, or the final norm) adds it to `x` before normalising. The
        // first block has nothing to add.
        match self.weights.residual() {
            Residual::Single => {}
            Residual::Hyper { .. } => {
                return Err(EngineError::Unsupported(
                    "hyper-connections, which the Vulkan backend does not run yet".to_owned(),
                ));
            }
        }
        let mut pending = false;
        for (layer, lv) in self.weights.layers().iter().zip(&self.layer_vectors) {
            match &lv.mixer_in {
                ConnectVectors::Norm(w) => norm(0, t, pending, *w)?,
            }
            match (&layer.mixer, &lv.mixer) {
                (Mixer::DeltaNet(_) | Mixer::Kimi(_), _) => {
                    return Err(EngineError::Unsupported(
                        "gated delta-net layers, which the Vulkan backend does not run yet"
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
                    },
                ) => {
                    let l = lw.kv_layer as usize;
                    self.gemv(pass, &lw.q, &b.n, &b.q, *q_bias, t)?;
                    self.gemv(pass, &lw.k, &b.n, &b.k, *k_bias, t)?;
                    self.gemv(pass, &lw.v, &b.n, &b.v, *v_bias, t)?;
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
                        Grid::Threads([token_words as usize, t, 1]),
                    )?;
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
                            slot_words,
                            key_base,
                            value_base,
                            token_words,
                            heads,
                            kv_heads,
                            head_dim,
                            block_tokens: layout.block_tokens,
                            f16,
                            tokens: count as u32,
                            scale: 1.0 / (head_dim as f32).sqrt(),
                            first_token: first as u32,
                            segs,
                        };
                        pass.run(
                            Kernel::Attention,
                            &attention,
                            &[
                                &b.q,
                                &b.partial,
                                &pool.buf,
                                &b.positions,
                                &b.table_offsets,
                                &b.block_tables,
                            ],
                            Grid::Groups([segs as usize, heads as usize, count]),
                        )?;
                        pass.run(
                            Kernel::AttentionCombine,
                            &attention,
                            &[&b.partial, &b.attn, &b.positions],
                            Grid::Groups([heads as usize, count, 1]),
                        )?;
                        first += count;
                    }

                    self.gemv(pass, &lw.o, &b.attn, &b.proj, *o_bias, t)?;
                }
            }
            pending = true;
            match &lv.ffn_in {
                ConnectVectors::Norm(w) => norm(0, t, pending, *w)?,
            }
            match (&layer.ffn, &lv.ffn) {
                (FeedForward::Moe(_), _) => {
                    return Err(EngineError::Unsupported(
                        "a mixture of experts on the Vulkan backend".to_owned(),
                    ));
                }
                (FeedForward::SwiGlu(lw), FfnVectors::SwiGlu) => {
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
                        Grid::Threads([cfg.intermediate_size as usize, t, 1]),
                    )?;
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
            norm(t - decode, decode, pending, self.final_norm)?;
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

    /// The longest context a driver that gives 65,535 rounds (Mesa 22.3's llvmpipe) computes
    /// with the combine kernel in work groups of 64: 6,465 strips of 8 segments, by hand.
    #[test]
    fn the_context_limit_is_where_the_combine_kernel_runs_out_of_rounds() {
        // 51,720 segments: 809 rounds of the first loop and the one that ends it, 65 of the
        // second, 6,465 strips of 10 rounds each, and the round that ends the strip loop.
        assert_eq!(combine_loop_rounds(51_720 * 64, 64), 810 + 65 + 64_650 + 1);
        assert_eq!(
            combine_loop_rounds(51_720 * 64 + 1, 64),
            810 + 65 + 64_660 + 1
        );
        let limit = LoopLimit::new(65_535, 64);
        assert_eq!((limit.rounds, limit.context), (65_535, 51_720 * 64));
        // Larger work groups share the segments among more invocations and so reach a little
        // further: 6,499 strips, with 408 rounds of the first loop and 129 of the second.
        assert_eq!(
            combine_loop_rounds(51_992 * 64, 128),
            408 + 129 + 64_990 + 1
        );
        assert_eq!(LoopLimit::new(65_535, 128).context, 51_992 * 64);
        assert!(combine_loop_rounds(51_992 * 64 + 1, 128) >= 65_535);
        // One token, one segment, one strip.
        assert_eq!(combine_loop_rounds(1, 64), 2 + 65 + 10 + 1);
        // A budget too small for anything allows no context at all; one that never runs out
        // allows every context.
        assert_eq!(LoopLimit::new(30, 64).context, 0);
        assert_eq!(LoopLimit::new(0, 64).context, 0);
        assert_eq!(LoopLimit::new(u32::MAX, 64).context, u32::MAX);
        for rounds in [78u32, 79, 88, 89, 200, 5000] {
            let limit = LoopLimit::new(rounds, 64);
            let fits = |c: u32| combine_loop_rounds(u64::from(c), 64) < u64::from(rounds);
            assert!(limit.context == 0 || fits(limit.context), "{rounds}");
            assert!(!fits(limit.context + 1), "{rounds}");
        }
    }

    /// The counts of the kernels whose loops do not grow with the context, by hand.
    #[test]
    fn the_other_kernels_loops_are_counted() {
        // Heads of 64 elements: two scores of two blocks of 8 fours (22 rounds, and the round
        // that takes each), the maxima and sums, two weights, one pair of elements.
        assert_eq!(attention_loop_rounds(64), 2 * 23 + 1 + 66 + 3 + 66 + 1);
        // Heads of 16: four fours left over and no block. Heads of 130: four blocks, the 32
        // fours they are, no four left over, and three shares of the 65 pairs.
        assert_eq!(attention_loop_rounds(16), 2 * 7 + 1 + 66 + 3 + 66 + 1);
        assert_eq!(attention_loop_rounds(130), 2 * 43 + 1 + 66 + 3 + 3 * 66 + 1);
        // 4,864 columns are 76 chunks of two 32s.
        assert_eq!(tile_loop_rounds(4864), 76 * 188 + 26);
        assert_eq!(tile_loop_rounds(1), 188 + 26);
        // 8 rows of 76 chunks in work groups of 1,024: a unit an invocation. One row of 76 in
        // work groups of 32: three units for the first invocations.
        assert_eq!(small_batch_loop_rounds(4864, 8, 1024), 136 + 1 + 77);
        assert_eq!(small_batch_loop_rounds(4864, 1, 32), 3 * 136 + 1 + 77);
        assert_eq!(norm_loop_rounds(896, 1024), 2 * 2 + 33 + 33);
        assert_eq!(norm_loop_rounds(4096, 128), 2 * 33 + 33 + 5);
    }

    #[test]
    fn a_work_group_of_the_small_batch_kernels_is_a_unit_an_invocation() {
        // 896 columns are 14 chunks: 73 rows are 1,022 units for 1,024 invocations.
        assert_eq!(gemv_rows(896, 1024), 73);
        // 4,864 columns are 76 chunks: 13 rows of them, or one on a device with small groups.
        assert_eq!(gemv_rows(4864, 1024), 13);
        assert_eq!(gemv_rows(4864, 128), 1);
        // A short row: one chunk, a row an invocation.
        assert_eq!(gemv_rows(64, 1024), 1024);
        assert_eq!(gemv_rows(33, 128), 128);
        // More chunks than invocations: one row, whose chunks the invocations take in turns;
        // the longest row the chunk sums have room for, and the first that is too long.
        assert_eq!(gemv_rows(1025 * CHUNK, 1024), 1);
        assert_eq!(gemv_rows(GEMV_PARTS * CHUNK, 1024), 1);
        assert_eq!(gemv_rows(GEMV_PARTS * CHUNK + 1, 1024), 0);
        for cols in (1..=GEMV_PARTS * CHUNK).step_by(7) {
            for threads in [32usize, 128, 1024] {
                let rows = gemv_rows(cols, threads);
                let chunks = cols.div_ceil(CHUNK);
                // The kernel's second step gives a row to an invocation, and its shared
                // memory holds every chunk sum.
                assert!((1..=threads).contains(&rows), "{cols} columns: {rows} rows");
                assert!(rows * chunks <= GEMV_PARTS, "{cols} columns: {rows} rows");
                // No invocation has two units unless one row is more than a unit each.
                assert!(rows == 1 || rows * chunks <= threads, "{cols}: {rows} rows");
            }
        }
    }

    #[test]
    fn a_batch_has_room_for_its_attention_calls() {
        // 512 tokens, 8 slots each, contexts of 4,096 (64 segments): 64 tokens a call.
        assert_eq!(most_attention_calls(512, 4096, 64), 8);
        // Contexts of 131,072 (2,048 segments): two tokens a call.
        assert_eq!(most_attention_calls(512, 4096, 2048), 256);
        // A buffer that holds one token's segments and no more: a call a token.
        assert_eq!(most_attention_calls(16, 2048, 2048), 16);
        assert_eq!(most_attention_calls(1, 64, 64), 1);
        // Every way of filling such a batch is computed in no more calls than that.
        for (tokens, most_segs) in [(64usize, 64usize), (96, 300), (7, 1000)] {
            let slots = (tokens * PARTIAL_SLOTS_PER_TOKEN).max(most_segs);
            let most = most_attention_calls(tokens, slots, most_segs);
            let longest = most_segs as u32 * SEGMENT - 1;
            for positions in [
                vec![longest; tokens],
                (0..tokens as u32).collect::<Vec<_>>(),
                (0..tokens as u32).map(|i| longest - i).collect(),
                (0..tokens as u32)
                    .map(|i| (i * 977) % (longest + 1))
                    .collect(),
            ] {
                let (mut first, mut calls) = (0, 0);
                while first < tokens {
                    let (count, _) = attention_call(&positions[first..], slots);
                    assert!(count >= 1);
                    first += count;
                    calls += 1;
                }
                assert!(
                    calls <= most,
                    "{tokens} tokens of {most_segs}: {calls} calls"
                );
            }
        }
    }

    #[test]
    fn a_batch_beyond_the_limit_is_refused_and_one_at_it_is_not() {
        // 200 rounds are enough for 13 strips: 104 segments, 6,656 tokens.
        let limit = LoopLimit::new(200, 64);
        assert_eq!(limit.context, 6656);
        let mut batch = ExecutionBatch::with_capacity(8, 2, 8);
        // Positions count from 0: position 6,655 attends over 6,656 tokens.
        batch.positions.extend([7, 6655, 3]);
        limit.check(&batch, "a device").unwrap();
        batch.positions.push(6656);
        let err = limit.check(&batch, "a device").unwrap_err().to_string();
        assert!(
            err.contains("a context of 6657 tokens")
                && err.contains("200 rounds")
                && err.contains("6656 tokens")
                && err.contains("`a device`"),
            "{err}"
        );
        batch.positions.clear();
        limit.check(&batch, "a device").unwrap();
    }
}
