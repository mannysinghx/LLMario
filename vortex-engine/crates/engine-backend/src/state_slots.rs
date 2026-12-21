//! The bookkeeping of Qwen4's per-sequence state slots, shared by the backends that run Qwen4
//! (the CPU and Metal): which slot each row continues, whether it may, and each slot's last
//! tokens for the n-gram hash. The state itself is the backend's.
//!
//! A slot holds one sequence's state. A row of a batch names its slot
//! (`ExecutionBatch::state_slots`). A row at position 0 starts the slot afresh; any other row
//! must continue the slot exactly where it stopped (the position after the last token it
//! computed), because the state cannot be wound back: a speculative draft's rejected tokens
//! cannot be undone, and a sequence cannot be recomputed from the middle. Anything else is
//! refused before the batch changes anything. Within one batch a slot's rows follow each other
//! in position order, and only its first row may start it afresh.
//!
//! If a batch fails part-way, the slots it touched are marked as having no state, so a later
//! row that tries to continue one is refused rather than computed on a half-updated state.

use crate::BackendOptions;
use crate::cpu::ple::{PleHash, ple_rows};
use crate::model::ModelWeights;
use engine_core::qwen4::Qwen4Config;
use engine_core::{EngineError, Result};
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

/// The slots' positions and token windows, and each token's slot in the current batch.
pub(crate) struct SlotBook {
    /// The position each slot continues at, or [`NO_STATE`].
    next_pos: Vec<u32>,
    /// The batch's view of `next_pos` while it is checked; it becomes `next_pos` when the batch
    /// succeeds.
    pending: Vec<u32>,
    /// The number of the last batch that used each slot.
    stamp: Vec<u64>,
    batches: u64,
    /// The n-gram hash's predecessors a slot keeps: `ngram - 1`, or 0 without n-gram
    /// embeddings.
    n_prev: usize,
    /// The last `n_prev` tokens of each slot, oldest first ([`MISSING`] where there is none).
    window: Vec<u32>,
    /// Each token's slot.
    token_slot: Vec<u32>,
}

impl SlotBook {
    /// The bookkeeping for `weights` (a Qwen4 model), or `None` for a model without recurrent
    /// state. A Qwen4 model needs at least one state slot; any other model takes none.
    pub(crate) fn for_model(
        weights: &ModelWeights,
        opts: &BackendOptions,
    ) -> Result<Option<SlotBook>> {
        if weights.config().recurrent_state_bytes() == 0 {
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
                "this model keeps a recurrent state per sequence: \
                 BackendOptions::state_slots must be at least 1"
                    .to_owned(),
            ));
        }
        let slots = opts.state_slots;
        let n_prev = weights
            .config()
            .qwen4
            .as_ref()
            .and_then(|q| q.ple.as_ref())
            .map_or(0, |p| p.ngram_size as usize - 1);
        Ok(Some(SlotBook {
            next_pos: vec![NO_STATE; slots],
            pending: vec![NO_STATE; slots],
            stamp: vec![0; slots],
            batches: 0,
            n_prev,
            window: vec![MISSING; slots * n_prev],
            token_slot: vec![0; opts.max_batch_tokens],
        }))
    }

    /// Checks the batch's state slots against the rules in the module documentation, changing
    /// nothing a later batch sees until [`finish`](Self::finish).
    pub(crate) fn check(&mut self, batch: &ExecutionBatch) -> Result<()> {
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

    /// Starts the batch [`check`](Self::check) accepted: each token's slot is noted, and every
    /// slot whose first row is at position 0 has its window cleared and is given to `clear`,
    /// which clears the backend's state of it.
    pub(crate) fn start(&mut self, batch: &ExecutionBatch, mut clear: impl FnMut(usize)) {
        let n_prev = self.n_prev;
        for (row, &slot) in batch.rows().zip(&batch.state_slots) {
            let s = slot as usize;
            if batch.positions[row.tokens.start] == 0 {
                clear(s);
                self.window[s * n_prev..(s + 1) * n_prev].fill(MISSING);
            }
            self.token_slot[row.tokens.clone()].fill(slot);
        }
    }

    /// Hashes every token's n-gram embedding rows into `rows` (one per head, token after
    /// token); the slots' windows move on. Nothing without n-gram embeddings.
    pub(crate) fn hash_ple(&mut self, q: &Qwen4Config, batch: &ExecutionBatch, rows: &mut [u32]) {
        let Some(p) = &q.ple else {
            return;
        };
        let n_prev = self.n_prev;
        let heads = p.num_heads() as usize;
        let hash = PleHash {
            ngram: p.ngram_size as usize,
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
                    &mut rows[i * heads..(i + 1) * heads],
                );
                if n_prev > 0 {
                    window.copy_within(1.., 0);
                    window[n_prev - 1] = token;
                }
            }
        }
    }

    /// The batch succeeded: its slots continue after its rows.
    pub(crate) fn finish(&mut self) {
        self.next_pos.copy_from_slice(&self.pending);
    }

    /// The batch failed part-way: its slots have no state to continue.
    pub(crate) fn abandon(&mut self, batch: &ExecutionBatch) {
        for &slot in &batch.state_slots {
            self.next_pos[slot as usize] = NO_STATE;
        }
    }

    /// Each token's slot, for the batch [`start`](Self::start) began.
    pub(crate) fn token_slot(&self) -> &[u32] {
        &self.token_slot
    }
}
