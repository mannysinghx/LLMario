//! Compute backends: the [`ComputeBackend`] trait and its implementations.
//!
//! - [`cpu::CpuBackend`]: the reference. Plain scalar Rust or NEON, chosen when it is built.
//!   Every other backend is tested against it.
//! - [`metal::MetalBackend`] (macOS): Apple-silicon GPUs. The KV pool and the model file are
//!   shared with the GPU without a copy.
//! - [`vulkan::VulkanBackend`]: any GPU with a Vulkan 1.3 driver. Weights and the KV pool are in
//!   device memory, and blocks move in and out on a transfer queue.
//!
//! A backend runs the forward pass of a dense Llama-3 or Qwen-2.5 model
//! ([`model::ModelWeights`]) over an [`ExecutionBatch`]: it writes each token's keys and values
//! into the paged KV pool ([`kv`]), attends over the blocks the batch's block tables name, and
//! returns one greedily chosen token per decode row.
//!
//! # The trait and `CLAUDE.md` §5.3
//!
//! The five methods of the specification are here with their names and arguments. Four things
//! differ, each because the specification's text cannot be met as written:
//!
//! - The two block copies take raw pointers that must stay valid until the returned fence
//!   signals, so they are `unsafe fn`.
//! - [`read_kv_block_async`](ComputeBackend::read_kv_block_async) is new: demoting a block from
//!   device memory needs a copy in the other direction.
//! - [`copy_kv_slot`](ComputeBackend::copy_kv_slot) is new: copy-on-write of a shared tail block.
//! - [`execute_batch_into`](ComputeBackend::execute_batch_into) is new and is what the decode
//!   loop calls. `execute_batch` returns a fresh `ExecutionResult`, whose vector is an
//!   allocation per call (invariant 1 forbids that); it remains as a wrapper for callers
//!   outside the loop.
//!
//! [`logits`](ComputeBackend::logits) is also new, for tests and for samplers other than greedy.

mod advice;
#[cfg(test)]
mod alloc_count;
mod batch;
pub mod cpu;
pub mod dequant;
pub mod f16;
pub mod kv;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod model;
pub mod recipe;
pub mod rope;
mod segments;
mod state_slots;
pub mod vulkan;

pub use advice::RowAdviceStats;
pub use kv::{HostKvStore, KvDtype, KvLayout, SharedPool};
pub use model::{
    AttentionBlock, Connect, DeltaNetBlock, FeedForward, Head, HyperMix, IndexerBlock, Inject,
    Layer, Matrix, Mixer, ModelWeights, MoeBlock, Pair, PleBlock, Residual, RopePairing,
    SharedExpert, SwiGluBlock,
};

use engine_core::{EngineError, Result};
use engine_proto::{ExecutionBatch, ExecutionResult};

#[cfg(target_endian = "big")]
compile_error!(
    "vortex-engine reads little-endian model files in place and needs a little-endian host"
);

/// A buffer a backend allocated, named by the backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferHandle(pub u32);

/// A pending block copy. [`ComputeBackend::poll_fence`] says when it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FenceId(pub u64);

/// What a backend is built for. Every buffer the decode loop uses is sized from these when the
/// backend is created, and a batch that exceeds them is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendOptions {
    /// Tokens per KV block: 16 or 32. Must match the cache's.
    pub block_tokens: u32,
    pub kv_dtype: KvDtype,
    /// Most tokens in one batch (prefill and decode together).
    pub max_batch_tokens: usize,
    /// Most rows in one batch.
    pub max_batch_rows: usize,
    /// Longest sequence, in tokens.
    pub max_context: usize,
    /// Sequences whose recurrent state the backend keeps, for a model that has one (Qwen4's
    /// delta-net layers): a batch row names one of these slots in
    /// `ExecutionBatch::state_slots`. The state is allocated when the backend is built. 0 for
    /// a model without recurrent state; a model with one is refused with 0.
    pub state_slots: usize,
}

impl Default for BackendOptions {
    fn default() -> Self {
        BackendOptions {
            block_tokens: 16,
            kv_dtype: KvDtype::F16,
            max_batch_tokens: 512 + 64,
            max_batch_rows: 64,
            max_context: 4096,
            state_slots: 0,
        }
    }
}

impl BackendOptions {
    pub(crate) fn validate(&self, max_positions: u32) -> Result<()> {
        let bad = |reason: String| Err(EngineError::Config(reason));
        if self.max_batch_tokens == 0 || self.max_batch_rows == 0 || self.max_context == 0 {
            return bad(
                "max_batch_tokens, max_batch_rows and max_context must not be 0".to_owned(),
            );
        }
        if self.max_context > max_positions as usize {
            return bad(format!(
                "max_context {} is beyond the model's {max_positions} positions",
                self.max_context
            ));
        }
        Ok(())
    }
}

pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;

    /// Allocates the KV pool: `num_blocks` slots for blocks of `block_bytes` bytes, which must
    /// be the block size of the backend's [`KvLayout`]. A backend has one pool.
    fn alloc_kv_pool(&mut self, num_blocks: usize, block_bytes: usize) -> Result<BufferHandle>;

    /// Starts copying a block from host memory into pool slot `dst_slot`.
    ///
    /// # Safety
    /// `src_ram` must be valid for reads of `len` bytes until [`poll_fence`](Self::poll_fence)
    /// returns true for the fence, and nothing may use the slot until then.
    unsafe fn copy_kv_block_async(
        &self,
        src_ram: *const u8,
        dst_slot: u32,
        len: usize,
    ) -> Result<FenceId>;

    /// Starts copying the block in pool slot `src_slot` to host memory.
    ///
    /// # Safety
    /// `dst_ram` must be valid for writes of `len` bytes, and not read, until
    /// [`poll_fence`](Self::poll_fence) returns true for the fence; nothing may write the slot
    /// until then.
    unsafe fn read_kv_block_async(
        &self,
        src_slot: u32,
        dst_ram: *mut u8,
        len: usize,
    ) -> Result<FenceId>;

    /// Whether the copy behind `fence` has finished. True for a fence the backend never issued.
    fn poll_fence(&self, fence: FenceId) -> bool;

    /// Copies the block in slot `src` over slot `dst`, and returns when it is done.
    fn copy_kv_slot(&mut self, src: u32, dst: u32) -> Result<()>;

    /// Runs a batch and writes its result into `out`, which is cleared first. Allocates nothing
    /// when `out` was created with room for the batch's decode rows.
    fn execute_batch_into(
        &mut self,
        batch: &ExecutionBatch,
        out: &mut ExecutionResult,
    ) -> Result<()>;

    /// Runs a batch. Allocates the result; the decode loop uses
    /// [`execute_batch_into`](Self::execute_batch_into).
    fn execute_batch(&mut self, batch: &ExecutionBatch) -> Result<ExecutionResult> {
        let mut out = ExecutionResult::with_capacity(batch.num_decode_seqs as usize);
        self.execute_batch_into(batch, &mut out)?;
        Ok(out)
    }

    /// The logits of batch row `row` from the last executed batch: one per vocabulary entry.
    /// `None` for a prefill row (those compute no logits) and for a row the batch did not have.
    fn logits(&self, row: usize) -> Option<&[f32]>;
}

/// Index of the largest logit; the lowest index wins a tie. A NaN anywhere is an error: a
/// model that produces one has gone wrong, and picking "some token" would hide it.
pub(crate) fn argmax(backend: &'static str, logits: &[f32]) -> Result<u32> {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            return Err(EngineError::Backend {
                backend,
                reason: format!("logit {i} is NaN"),
            });
        }
        if v > best_value {
            best = i;
            best_value = v;
        }
    }
    Ok(best as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_takes_the_first_maximum_and_refuses_nan() {
        assert_eq!(argmax("test", &[0.5, 2.0, -1.0, 2.0]).unwrap(), 1);
        assert_eq!(argmax("test", &[f32::NEG_INFINITY, -3.0]).unwrap(), 1);
        let err = argmax("test", &[0.0, f32::NAN]).unwrap_err();
        assert!(err.to_string().contains("logit 1 is NaN"), "{err}");
    }

    #[test]
    fn options_are_checked() {
        let ok = BackendOptions::default();
        assert!(ok.validate(4096).is_ok());
        assert!(ok.validate(4095).is_err());
        let zero = BackendOptions {
            max_batch_rows: 0,
            ..BackendOptions::default()
        };
        assert!(zero.validate(4096).is_err());
    }
}
