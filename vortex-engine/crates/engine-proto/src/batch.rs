//! `ExecutionBatch` and `ExecutionResult`: what the control plane asks of the execution plane
//! and what comes back. The fields are those of `CLAUDE.md` §5.2, unchanged; this module fixes
//! what they mean, because the specification gives only the names.
//!
//! # Layout of a batch
//!
//! A batch is a list of **rows**, `context_lens.len()` of them. A row is a run of adjacent
//! tokens of one sequence. Usually a sequence has one row in a batch; see "Several rows of one
//! sequence" for when it has more.
//!
//! - Row `r`'s block table is `block_tables[block_table_offsets[r] .. block_table_offsets[r + 1]]`
//!   (so `block_table_offsets` has one more entry than there are rows). Entry `i` is the tier-0
//!   slot of the block that holds the row's tokens `i * B .. (i + 1) * B`, where `B` is the KV
//!   block size in tokens.
//! - `context_lens[r]` is the length of the row's sequence once this batch's tokens are in it.
//! - `token_ids`, `positions` and `slot_mapping` have one entry per token to compute. A row's
//!   tokens are adjacent, their positions rise by one, and the last has position
//!   `context_lens[r] - 1`. A row therefore owns `context_lens[r] - positions[first]` tokens, and
//!   no per-token row index is needed.
//! - `slot_mapping[t]` is where token `t`'s keys and values are written:
//!   `block_table[position / B] * B + position % B`.
//! - **Prefill rows come first**, then `num_decode_seqs` **decode rows of exactly one token**.
//!   Prefill tokens (`num_prefill_tokens` of them) produce no output. Each decode row produces
//!   one sampled token. A prompt's last token is scheduled as a decode row, which is how the
//!   first generated token is obtained.
//!
//! # Several rows of one sequence
//!
//! A sequence may have more than one row in a batch, as long as its rows come in position
//! order and each row's block table covers its own `context_lens` entry. A backend stores the
//! keys and values of every token of the batch before any token attends, so a row sees what
//! the sequence's earlier rows in the same batch stored. Two uses:
//!
//! - **Checking a speculative draft.** The last sampled token and `k` drafted tokens go in as
//!   `k + 1` decode rows at consecutive positions. Row `i`'s sampled token is what the model
//!   produces after the draft's first `i` tokens, so the draft is checked in one batch.
//! - **The end of a prompt.** The last prefill chunk and the prompt's last token (a decode
//!   row) can share a batch.
//!
//! `engine-backend`'s parity tests prove both, bit for bit, on every backend
//! (`several_decode_rows_of_one_sequence`).
//!
//! # Recurrent state
//!
//! A model with a per-sequence state besides its keys and values (Qwen4's delta-net layers)
//! needs to know which state each row continues. `state_slots` then holds one backend state
//! slot per row ([`ExecutionBatch::push_row_with_state`]); for every other model it is empty.
//! A batch has a state slot for every row or for none. The backend keeps the state, and the
//! rules for using a slot (a row at position 0 starts it afresh; any other row continues it
//! exactly where it stopped) are the backend's to check.
//!
//! # Rows in the result
//!
//! The batch carries no sequence identifiers, so `ExecutionResult::sampled_tokens` names a
//! sequence by its **row index in the batch** (as `u64`). The scheduler maps rows back to its
//! own sequence ids through `batch_id`.
//!
//! # No allocation after start-up
//!
//! [`ExecutionBatch::with_capacity`] sizes every vector once. [`ExecutionBatch::push_row`]
//! refuses a row that would not fit instead of growing a vector, so filling a recycled batch can
//! never allocate (`CLAUDE.md` §4, invariant 1).

use engine_core::{EngineError, Result};
use std::ops::Range;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecutionBatch {
    pub batch_id: u64,
    pub num_prefill_tokens: u32,
    pub num_decode_seqs: u32,
    pub token_ids: Vec<u32>,
    pub positions: Vec<u32>,
    /// Target KV slot per token.
    pub slot_mapping: Vec<u32>,
    /// Flattened `SequenceBlockTable.gpu_slot_table` of every row.
    pub block_tables: Vec<u32>,
    pub block_table_offsets: Vec<u32>,
    pub context_lens: Vec<u32>,
    /// One recurrent-state slot per row, or empty for a model without recurrent state (see
    /// "Recurrent state" in the module documentation). An addition to `CLAUDE.md` §5.2.
    pub state_slots: Vec<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecutionResult {
    pub batch_id: u64,
    /// `(row index in the batch, next token id)`, one per decode row.
    pub sampled_tokens: Vec<(u64, u32)>,
    pub telemetry_us: u64,
}

/// One row of a batch, as [`ExecutionBatch::rows`] yields it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchRow<'a> {
    /// Indices into `token_ids`, `positions` and `slot_mapping`.
    pub tokens: Range<usize>,
    pub block_table: &'a [u32],
    pub context_len: u32,
    /// Whether the row is a decode row (one token, one sampled token back).
    pub decode: bool,
    /// The row's recurrent-state slot, if the batch has them.
    pub state_slot: Option<u32>,
}

fn violation(reason: String) -> EngineError {
    EngineError::Protocol(format!("execution batch: {reason}"))
}

impl ExecutionBatch {
    /// A batch whose vectors can hold `max_tokens` tokens, `max_rows` rows and
    /// `max_table_entries` block-table entries without growing.
    pub fn with_capacity(max_tokens: usize, max_rows: usize, max_table_entries: usize) -> Self {
        ExecutionBatch {
            batch_id: 0,
            num_prefill_tokens: 0,
            num_decode_seqs: 0,
            token_ids: Vec::with_capacity(max_tokens),
            positions: Vec::with_capacity(max_tokens),
            slot_mapping: Vec::with_capacity(max_tokens),
            block_tables: Vec::with_capacity(max_table_entries),
            block_table_offsets: Vec::with_capacity(max_rows + 1),
            context_lens: Vec::with_capacity(max_rows),
            state_slots: Vec::with_capacity(max_rows),
        }
    }

    /// Empties the batch for reuse. Capacity is kept.
    pub fn clear(&mut self) {
        self.num_prefill_tokens = 0;
        self.num_decode_seqs = 0;
        self.token_ids.clear();
        self.positions.clear();
        self.slot_mapping.clear();
        self.block_tables.clear();
        self.block_table_offsets.clear();
        self.context_lens.clear();
        self.state_slots.clear();
    }

    pub fn num_rows(&self) -> usize {
        self.context_lens.len()
    }

    pub fn num_tokens(&self) -> usize {
        self.token_ids.len()
    }

    /// Appends one row: `tokens` at positions `first_position..`, written to `slots`, attending
    /// over `block_table`. A decode row has exactly one token. Prefill rows must all be pushed
    /// before the first decode row.
    ///
    /// Nothing is changed if the row is refused, and a row that does not fit in the capacity the
    /// batch was created with is refused rather than grown into.
    pub fn push_row(
        &mut self,
        first_position: u32,
        tokens: &[u32],
        slots: &[u32],
        block_table: &[u32],
        decode: bool,
    ) -> Result<()> {
        if !self.state_slots.is_empty() {
            return Err(violation(
                "a row without a state slot in a batch whose rows have them".to_owned(),
            ));
        }
        self.push_any_row(first_position, tokens, slots, block_table, decode)
    }

    /// As [`push_row`](Self::push_row), for a model with recurrent state: the row continues
    /// (or, at position 0, starts) the state in backend slot `state_slot`. Every row of the
    /// batch must have one.
    pub fn push_row_with_state(
        &mut self,
        first_position: u32,
        tokens: &[u32],
        slots: &[u32],
        block_table: &[u32],
        decode: bool,
        state_slot: u32,
    ) -> Result<()> {
        if self.state_slots.len() != self.context_lens.len() {
            return Err(violation(
                "a row with a state slot in a batch whose rows have none".to_owned(),
            ));
        }
        if self.state_slots.len() == self.state_slots.capacity() {
            return Err(violation(format!(
                "a state slot does not fit: {} of {} are in use",
                self.state_slots.len(),
                self.state_slots.capacity()
            )));
        }
        self.push_any_row(first_position, tokens, slots, block_table, decode)?;
        self.state_slots.push(state_slot);
        Ok(())
    }

    fn push_any_row(
        &mut self,
        first_position: u32,
        tokens: &[u32],
        slots: &[u32],
        block_table: &[u32],
        decode: bool,
    ) -> Result<()> {
        let n = tokens.len();
        if n == 0 || slots.len() != n {
            return Err(violation(format!(
                "a row needs at least one token and one slot per token, got {n} tokens and {} slots",
                slots.len()
            )));
        }
        if decode && n != 1 {
            return Err(violation(format!("a decode row has one token, got {n}")));
        }
        if !decode && self.num_decode_seqs != 0 {
            return Err(violation(
                "prefill rows must come before decode rows".to_owned(),
            ));
        }
        let context_len = u32::try_from(n)
            .ok()
            .and_then(|n| first_position.checked_add(n))
            .ok_or_else(|| violation("a row's positions overflow u32".to_owned()))?;
        let table_end = u32::try_from(self.block_tables.len() + block_table.len())
            .map_err(|_| violation("block tables overflow u32".to_owned()))?;
        let offsets_needed = if self.block_table_offsets.is_empty() {
            2
        } else {
            1
        };
        let fits = self.token_ids.len() + n <= self.token_ids.capacity()
            && self.positions.len() + n <= self.positions.capacity()
            && self.slot_mapping.len() + n <= self.slot_mapping.capacity()
            && self.block_tables.len() + block_table.len() <= self.block_tables.capacity()
            && self.block_table_offsets.len() + offsets_needed
                <= self.block_table_offsets.capacity()
            && self.context_lens.len() < self.context_lens.capacity();
        if !fits {
            return Err(violation(format!(
                "a row of {n} tokens and {} table entries does not fit: {} of {} tokens, {} of {} \
                 rows and {} of {} table entries are in use",
                block_table.len(),
                self.token_ids.len(),
                self.token_ids.capacity(),
                self.context_lens.len(),
                self.context_lens.capacity(),
                self.block_tables.len(),
                self.block_tables.capacity(),
            )));
        }

        if self.block_table_offsets.is_empty() {
            self.block_table_offsets.push(0);
        }
        self.token_ids.extend_from_slice(tokens);
        self.positions.extend(first_position..context_len);
        self.slot_mapping.extend_from_slice(slots);
        self.block_tables.extend_from_slice(block_table);
        self.block_table_offsets.push(table_end);
        self.context_lens.push(context_len);
        if decode {
            self.num_decode_seqs += 1;
        } else {
            // `n` fits in u32 (checked above).
            self.num_prefill_tokens += n as u32;
        }
        Ok(())
    }

    /// The rows of a batch that [`validate`](Self::validate) accepts. On a batch it would
    /// reject, the iterator stops early instead of panicking.
    pub fn rows(&self) -> impl Iterator<Item = BatchRow<'_>> {
        let first_decode_row = self
            .num_rows()
            .saturating_sub(self.num_decode_seqs as usize);
        let mut cursor = 0usize;
        (0..self.num_rows()).map_while(move |r| {
            let context_len = self.context_lens[r];
            let first_position = *self.positions.get(cursor)?;
            let count = context_len.checked_sub(first_position)? as usize;
            let tokens = cursor..cursor.checked_add(count)?;
            if count == 0 || tokens.end > self.token_ids.len() {
                return None;
            }
            let table = *self.block_table_offsets.get(r)? as usize
                ..*self.block_table_offsets.get(r + 1)? as usize;
            let block_table = self.block_tables.get(table)?;
            cursor = tokens.end;
            Some(BatchRow {
                tokens,
                block_table,
                context_len,
                decode: r >= first_decode_row,
                state_slot: self.state_slots.get(r).copied(),
            })
        })
    }

    /// Checks every rule in the module documentation, for KV blocks of `block_tokens` tokens.
    /// An empty batch is valid.
    pub fn validate(&self, block_tokens: u32) -> Result<()> {
        if block_tokens == 0 {
            return Err(violation("block size is zero".to_owned()));
        }
        let tokens = self.token_ids.len();
        let rows = self.num_rows();
        if self.positions.len() != tokens || self.slot_mapping.len() != tokens {
            return Err(violation(format!(
                "{tokens} token ids, {} positions and {} slots",
                self.positions.len(),
                self.slot_mapping.len()
            )));
        }
        let counted = u64::from(self.num_prefill_tokens) + u64::from(self.num_decode_seqs);
        if counted != tokens as u64 {
            return Err(violation(format!(
                "{} prefill tokens and {} decode rows do not add up to {tokens} tokens",
                self.num_prefill_tokens, self.num_decode_seqs
            )));
        }
        if self.num_decode_seqs as usize > rows {
            return Err(violation(format!(
                "{} decode rows in a batch of {rows} rows",
                self.num_decode_seqs
            )));
        }
        if !self.state_slots.is_empty() && self.state_slots.len() != rows {
            return Err(violation(format!(
                "{} state slots for {rows} rows: a batch has one per row or none",
                self.state_slots.len()
            )));
        }
        if rows == 0 {
            return if self.block_table_offsets.len() <= 1 && self.block_tables.is_empty() {
                Ok(())
            } else {
                Err(violation("block tables without rows".to_owned()))
            };
        }
        let offsets = &self.block_table_offsets;
        if offsets.len() != rows + 1
            || offsets[0] != 0
            || offsets[rows] as usize != self.block_tables.len()
            || offsets.windows(2).any(|w| w[0] > w[1])
        {
            return Err(violation(format!(
                "block_table_offsets must hold {} rising offsets from 0 to {}",
                rows + 1,
                self.block_tables.len()
            )));
        }

        let first_decode_row = rows - self.num_decode_seqs as usize;
        let mut cursor = 0usize;
        for r in 0..rows {
            let context_len = self.context_lens[r];
            let table = &self.block_tables[offsets[r] as usize..offsets[r + 1] as usize];
            let Some(&first_position) = self.positions.get(cursor) else {
                return Err(violation(format!("row {r} has no tokens")));
            };
            if first_position >= context_len {
                return Err(violation(format!(
                    "row {r} starts at position {first_position} but its context length is \
                     {context_len}"
                )));
            }
            let count = (context_len - first_position) as usize;
            if cursor + count > tokens {
                return Err(violation(format!(
                    "row {r} needs {count} tokens, {} are left",
                    tokens - cursor
                )));
            }
            if r >= first_decode_row && count != 1 {
                return Err(violation(format!("decode row {r} has {count} tokens")));
            }
            if (table.len() as u64) * u64::from(block_tokens) < u64::from(context_len) {
                return Err(violation(format!(
                    "row {r} has {} blocks for a context of {context_len} tokens",
                    table.len()
                )));
            }
            for (i, t) in (cursor..cursor + count).enumerate() {
                let position = first_position + i as u32;
                if self.positions[t] != position {
                    return Err(violation(format!(
                        "token {t} of row {r} has position {}, expected {position}",
                        self.positions[t]
                    )));
                }
                let block = table[(position / block_tokens) as usize];
                let slot =
                    u64::from(block) * u64::from(block_tokens) + u64::from(position % block_tokens);
                if u64::from(self.slot_mapping[t]) != slot {
                    return Err(violation(format!(
                        "token {t} of row {r} maps to slot {}, its block table says {slot}",
                        self.slot_mapping[t]
                    )));
                }
            }
            cursor += count;
        }
        if cursor != tokens {
            return Err(violation(format!(
                "{} tokens belong to no row",
                tokens - cursor
            )));
        }
        // Rows are prefill first, so the prefill rows own exactly the prefill tokens.
        let prefill: usize = self
            .rows()
            .filter(|row| !row.decode)
            .map(|row| row.tokens.len())
            .sum();
        if prefill != self.num_prefill_tokens as usize {
            return Err(violation(format!(
                "prefill rows hold {prefill} tokens, the header says {}",
                self.num_prefill_tokens
            )));
        }
        Ok(())
    }
}

impl ExecutionResult {
    /// A result that can report `max_decode_rows` sampled tokens without growing.
    pub fn with_capacity(max_decode_rows: usize) -> Self {
        ExecutionResult {
            batch_id: 0,
            sampled_tokens: Vec::with_capacity(max_decode_rows),
            telemetry_us: 0,
        }
    }

    /// Empties the result for reuse. Capacity is kept.
    pub fn clear(&mut self) {
        self.sampled_tokens.clear();
        self.telemetry_us = 0;
    }

    /// Checks the result against the batch it answers: the same id, and one sampled token for
    /// each decode row, in row order.
    pub fn validate_for(&self, batch: &ExecutionBatch) -> Result<()> {
        if self.batch_id != batch.batch_id {
            return Err(EngineError::Protocol(format!(
                "result for batch {} received for batch {}",
                self.batch_id, batch.batch_id
            )));
        }
        let decode = batch.num_decode_seqs as usize;
        let first_decode_row = (batch.num_rows() - decode.min(batch.num_rows())) as u64;
        let in_order = self.sampled_tokens.len() == decode
            && self
                .sampled_tokens
                .iter()
                .zip(first_decode_row..)
                .all(|(&(row, _), expected)| row == expected);
        if in_order {
            Ok(())
        } else {
            Err(EngineError::Protocol(format!(
                "batch {} has {decode} decode rows starting at row {first_decode_row}, the result \
                 names rows {:?}",
                batch.batch_id,
                self.sampled_tokens
                    .iter()
                    .map(|&(row, _)| row)
                    .collect::<Vec<_>>()
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: u32 = 16;

    /// Slots for `count` tokens from `first_position`, given a row's block table.
    fn slots(table: &[u32], first_position: u32, count: u32) -> Vec<u32> {
        (first_position..first_position + count)
            .map(|p| table[(p / B) as usize] * B + p % B)
            .collect()
    }

    /// Two prefill rows and two decode rows.
    fn sample() -> ExecutionBatch {
        let mut batch = ExecutionBatch::with_capacity(64, 8, 32);
        batch.batch_id = 7;
        // Row 0: tokens 10..40 of a sequence (30 tokens over blocks 0, 1 and 2).
        let t0 = [5, 9, 2];
        let ids: Vec<u32> = (100..130).collect();
        batch
            .push_row(10, &ids, &slots(&t0, 10, 30), &t0, false)
            .unwrap();
        // Row 1: the first 3 tokens of a new sequence.
        let t1 = [4];
        batch
            .push_row(0, &[1, 2, 3], &slots(&t1, 0, 3), &t1, false)
            .unwrap();
        // Rows 2 and 3: one decode token each, at positions 16 and 47.
        let t2 = [7, 8];
        batch
            .push_row(16, &[77], &slots(&t2, 16, 1), &t2, true)
            .unwrap();
        let t3 = [5, 9, 11];
        batch
            .push_row(47, &[78], &slots(&t3, 47, 1), &t3, true)
            .unwrap();
        batch
    }

    #[test]
    fn a_built_batch_is_valid_and_lays_out_as_documented() {
        let batch = sample();
        batch.validate(B).unwrap();
        assert_eq!(batch.num_rows(), 4);
        assert_eq!(batch.num_tokens(), 35);
        assert_eq!(batch.num_prefill_tokens, 33);
        assert_eq!(batch.num_decode_seqs, 2);
        assert_eq!(batch.block_table_offsets, [0, 3, 4, 6, 9]);
        assert_eq!(batch.context_lens, [40, 3, 17, 48]);
        assert_eq!(batch.positions[..3], [10, 11, 12]);
        // Position 16 of row 0 is the first token of its second block (slot 9).
        assert_eq!(batch.slot_mapping[6], 9 * B);
        // Row 2's decode token: position 16 is offset 0 of block 8.
        assert_eq!(batch.slot_mapping[33], 8 * B);
        // Row 3's decode token: position 47 is offset 15 of block 11.
        assert_eq!(batch.slot_mapping[34], 11 * B + 15);

        let rows: Vec<_> = batch.rows().collect();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].tokens, 0..30);
        assert_eq!(rows[0].block_table, [5, 9, 2]);
        assert!(!rows[0].decode && !rows[1].decode);
        assert_eq!(rows[1].tokens, 30..33);
        assert_eq!(rows[2].tokens, 33..34);
        assert_eq!(rows[3].tokens, 34..35);
        assert_eq!(rows[3].context_len, 48);
        assert!(rows[2].decode && rows[3].decode);
    }

    #[test]
    fn an_empty_batch_is_valid() {
        let mut batch = ExecutionBatch::with_capacity(8, 2, 4);
        batch.validate(B).unwrap();
        assert_eq!(batch.rows().count(), 0);
        batch.push_row(0, &[1], &[0], &[0], true).unwrap();
        batch.clear();
        batch.validate(B).unwrap();
        ExecutionBatch::default().validate(B).unwrap();
    }

    #[test]
    fn push_row_refuses_bad_rows_and_changes_nothing() {
        let mut batch = sample();
        let before = batch.clone();
        let table = [3];
        // No tokens; slots of the wrong length; a decode row of two tokens.
        assert!(batch.push_row(0, &[], &[], &table, false).is_err());
        assert!(batch.push_row(0, &[1, 2], &[48], &table, false).is_err());
        assert!(batch.push_row(0, &[1, 2], &[48, 49], &table, true).is_err());
        // A prefill row after decode rows.
        assert!(batch.push_row(0, &[1], &[48], &table, false).is_err());
        // Positions that overflow.
        assert!(batch.push_row(u32::MAX, &[1], &[48], &table, true).is_err());
        assert_eq!(batch, before);
    }

    #[test]
    fn a_full_batch_refuses_a_row_instead_of_growing() {
        let mut batch = ExecutionBatch::with_capacity(4, 2, 2);
        let pointers = |b: &ExecutionBatch| {
            (
                b.token_ids.as_ptr(),
                b.positions.as_ptr(),
                b.slot_mapping.as_ptr(),
                b.block_tables.as_ptr(),
                b.block_table_offsets.as_ptr(),
                b.context_lens.as_ptr(),
            )
        };
        let at_start = pointers(&batch);
        for round in 0..3u32 {
            batch.clear();
            batch.batch_id = u64::from(round);
            batch
                .push_row(0, &[1, 2, 3], &[0, 1, 2], &[0], false)
                .unwrap();
            // Too many tokens (2 more would make 5).
            let err = batch
                .push_row(0, &[1, 2], &[16, 17], &[1], false)
                .unwrap_err();
            assert!(matches!(err, EngineError::Protocol(_)), "{err}");
            // Too many table entries.
            assert!(batch.push_row(0, &[1], &[16], &[1, 2], true).is_err());
            batch.push_row(0, &[9], &[16], &[1], true).unwrap();
            // Too many rows.
            assert!(batch.push_row(0, &[9], &[16], &[], true).is_err());
            batch.validate(B).unwrap();
            assert_eq!(pointers(&batch), at_start, "no vector was reallocated");
        }
    }

    #[test]
    fn validate_catches_each_kind_of_damage() {
        type Damage = fn(&mut ExecutionBatch);
        let cases: [(&str, Damage); 14] = [
            ("positions shorter", |b| {
                b.positions.pop();
            }),
            ("slots shorter", |b| {
                b.slot_mapping.pop();
            }),
            ("prefill count", |b| b.num_prefill_tokens += 1),
            ("decode count", |b| b.num_decode_seqs += 1),
            ("prefill and decode swapped", |b| {
                b.num_prefill_tokens -= 1;
                b.num_decode_seqs += 1;
            }),
            ("more decode rows than rows", |b| {
                b.num_decode_seqs = 5;
                b.num_prefill_tokens = 30;
            }),
            ("offsets too short", |b| {
                b.block_table_offsets.pop();
            }),
            ("offsets not rising", |b| b.block_table_offsets[1] = 5),
            ("first offset", |b| b.block_table_offsets[0] = 1),
            ("table too short for the context", |b| {
                b.context_lens[3] = 49;
            }),
            ("a gap in positions", |b| b.positions[5] = 99),
            ("a wrong slot", |b| b.slot_mapping[12] += 1),
            ("row starts past its context", |b| b.context_lens[1] = 0),
            ("a token no row owns", |b| {
                b.token_ids.push(1);
                b.positions.push(48);
                b.slot_mapping.push(0);
                b.num_decode_seqs += 1;
            }),
        ];
        for (name, damage) in cases {
            let mut batch = sample();
            damage(&mut batch);
            let err = batch.validate(B).expect_err(name);
            assert!(matches!(err, EngineError::Protocol(_)), "{name}: {err}");
            // Walking a damaged batch must not panic.
            let _ = batch.rows().count();
        }
        assert!(sample().validate(0).is_err());
        // The same batch is wrong for another block size.
        assert!(sample().validate(32).is_err());
    }

    #[test]
    fn state_slots_go_with_every_row_or_none() {
        let t = [3];
        let mut batch = ExecutionBatch::with_capacity(8, 2, 4);
        batch
            .push_row_with_state(0, &[1, 2], &slots(&t, 0, 2), &t, false, 5)
            .unwrap();
        // A row without a slot cannot join, and nothing changes.
        let before = batch.clone();
        assert!(batch.push_row(2, &[9], &slots(&t, 2, 1), &t, true).is_err());
        assert_eq!(batch, before);
        batch
            .push_row_with_state(2, &[9], &slots(&t, 2, 1), &t, true, 1)
            .unwrap();
        batch.validate(B).unwrap();
        let got: Vec<_> = batch.rows().map(|r| r.state_slot).collect();
        assert_eq!(got, [Some(5), Some(1)]);
        // A third row does not fit, and changes nothing.
        let before = batch.clone();
        assert!(
            batch
                .push_row_with_state(3, &[9], &slots(&t, 3, 1), &t, true, 2)
                .is_err()
        );
        assert_eq!(batch, before);
        // Clearing keeps the capacity.
        let capacity = batch.state_slots.capacity();
        batch.clear();
        assert!(batch.state_slots.is_empty());
        assert_eq!(batch.state_slots.capacity(), capacity);

        // A row with a slot cannot join rows without.
        let mut plain = ExecutionBatch::with_capacity(8, 2, 4);
        plain
            .push_row(0, &[1], &slots(&t, 0, 1), &t, false)
            .unwrap();
        assert!(
            plain
                .push_row_with_state(1, &[2], &slots(&t, 1, 1), &t, true, 0)
                .is_err()
        );
        assert!(plain.rows().all(|r| r.state_slot.is_none()));

        // A count that is neither 0 nor the rows is refused.
        let mut damaged = sample();
        damaged.state_slots.push(0);
        assert!(matches!(damaged.validate(B), Err(EngineError::Protocol(_))));
    }

    #[test]
    fn a_result_is_checked_against_its_batch() {
        let batch = sample();
        let mut result = ExecutionResult::with_capacity(4);
        result.batch_id = 7;
        result.sampled_tokens.extend([(2, 500), (3, 501)]);
        result.validate_for(&batch).unwrap();

        result.batch_id = 8;
        assert!(result.validate_for(&batch).is_err());
        result.batch_id = 7;
        result.sampled_tokens[1].0 = 1;
        assert!(
            result.validate_for(&batch).is_err(),
            "row 1 is a prefill row"
        );
        result.sampled_tokens.pop();
        assert!(
            result.validate_for(&batch).is_err(),
            "a decode row is missing"
        );

        let capacity = result.sampled_tokens.capacity();
        result.clear();
        assert!(result.sampled_tokens.is_empty());
        assert_eq!(result.sampled_tokens.capacity(), capacity);
        result
            .validate_for(&ExecutionBatch {
                batch_id: 7,
                ..ExecutionBatch::default()
            })
            .unwrap();
    }
}
