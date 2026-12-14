//! The checks every backend makes before it indexes anything with a batch or a slot number.

use crate::BackendOptions;
use engine_core::{EngineError, Result};
use engine_proto::ExecutionBatch;

/// Checks everything about a batch that a forward pass indexes with: its own structure, the
/// sizes the backend was built for, token ids against the vocabulary and block tables against
/// the pool.
pub(crate) fn check_batch(
    batch: &ExecutionBatch,
    opts: &BackendOptions,
    vocab: u32,
    pool_slots: u32,
) -> Result<()> {
    batch.validate(opts.block_tokens)?;
    let bad = |reason: String| Err(EngineError::Protocol(format!("execution batch: {reason}")));
    if batch.num_tokens() > opts.max_batch_tokens {
        return bad(format!(
            "{} tokens, the backend was built for {}",
            batch.num_tokens(),
            opts.max_batch_tokens
        ));
    }
    if batch.num_rows() > opts.max_batch_rows {
        return bad(format!(
            "{} rows, the backend was built for {}",
            batch.num_rows(),
            opts.max_batch_rows
        ));
    }
    if let Some(len) = batch
        .context_lens
        .iter()
        .find(|&&len| len as usize > opts.max_context)
    {
        return bad(format!(
            "a sequence of {len} tokens, the backend was built for {}",
            opts.max_context
        ));
    }
    if let Some(id) = batch.token_ids.iter().find(|&&id| id >= vocab) {
        return bad(format!("token id {id}, the vocabulary has {vocab} entries"));
    }
    if let Some(slot) = batch.block_tables.iter().find(|&&s| s >= pool_slots) {
        return bad(format!(
            "block table names slot {slot}, the pool has {pool_slots}"
        ));
    }
    if let Some(slot) = batch
        .state_slots
        .iter()
        .find(|&&s| s as usize >= opts.state_slots)
    {
        return bad(format!(
            "a row names state slot {slot}, the backend keeps {}",
            opts.state_slots
        ));
    }
    Ok(())
}

/// Checks a block copy of `len` bytes to or from `slot`.
pub(crate) fn check_slot(slot: u32, len: usize, pool_slots: u32, slot_bytes: usize) -> Result<()> {
    if slot >= pool_slots || len > slot_bytes {
        return Err(EngineError::Protocol(format!(
            "block copy of {len} bytes for slot {slot}: the pool has {pool_slots} slots of \
             {slot_bytes} bytes"
        )));
    }
    Ok(())
}
