//! Hinting each batch's table rows to the OS before they are read (stage 8,
//! docs/STAGE8_ROW_ADVICE_DESIGN.md).
//!
//! The rows a batch reads from the token embedding and from Qwen4's n-gram table are known
//! before the gathers start. Read one after another, cold rows of a mapped file are page faults
//! that wait for each other: 16 rows of the real n-gram table took about 2 ms a token on new
//! text. Asking the OS for all of them first (`MADV_WILLNEED`) lets the reads overlap: about
//! 0.4 ms (docs/stage8-host/fault_bench.rs).
//!
//! A hint never changes what is read and never fails a batch. If the OS refuses, the backend
//! warns once and keeps counting; after [`FAILURES_BEFORE_OFF`] refusals in a row it warns
//! again and stops hinting, and the rows are read as before. The counts are a backend's
//! `row_advice()`.

use crate::model::{Matrix, ModelWeights};

/// Rows hinted since a backend was built: its `row_advice()`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RowAdviceStats {
    /// Token embedding rows hinted, the OS accepting.
    pub embed_rows: u64,
    /// N-gram table rows hinted, the OS accepting.
    pub ngram_rows: u64,
    /// Rows past their matrix, not hinted (the gather that reads them reports them).
    pub skipped: u64,
    /// Hints the OS (or the range check) refused.
    pub failures: u64,
    /// Turned off after [`FAILURES_BEFORE_OFF`] refusals in a row.
    pub disabled: bool,
}

/// Which table a row is from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Table {
    Embedding,
    Ngram,
}

impl Table {
    fn name(self) -> &'static str {
        match self {
            Table::Embedding => "token embedding",
            Table::Ngram => "n-gram embedding",
        }
    }
}

/// Refusals in a row after which hinting stops.
pub(crate) const FAILURES_BEFORE_OFF: u32 = 64;

/// A backend's hinting: whether it is on, its counts, and the error policy.
#[derive(Debug)]
pub(crate) struct Advisor {
    on: bool,
    stats: RowAdviceStats,
    /// Refusals since the last accepted hint.
    run: u32,
    /// Whether the first refusal has been warned about.
    warned: bool,
    /// Warnings given (at most two): for tests.
    warnings: u8,
}

impl Advisor {
    /// Hinting on, nothing counted.
    pub(crate) fn new() -> Advisor {
        Advisor {
            on: true,
            stats: RowAdviceStats::default(),
            run: 0,
            warned: false,
            warnings: 0,
        }
    }

    /// Turns hinting on or off. Turning it on clears a turn-off after refusals.
    pub(crate) fn set(&mut self, on: bool) {
        self.on = on;
        self.run = 0;
        self.stats.disabled = false;
    }

    pub(crate) fn stats(&self) -> RowAdviceStats {
        self.stats
    }

    /// Hints rows `rows` of `m`, a table of `w`. Never fails; allocates nothing.
    pub(crate) fn advise(&mut self, w: &ModelWeights, m: &Matrix, rows: &[u32], table: Table) {
        self.advise_with(rows, m.rows, table, |row| w.will_need_row(m, row));
    }

    /// The loop of [`advise`](Self::advise), with the hint passed in so that tests can see
    /// exactly which rows are hinted. `limit` is the matrix's rows.
    fn advise_with(
        &mut self,
        rows: &[u32],
        limit: usize,
        table: Table,
        mut hint: impl FnMut(usize) -> std::io::Result<()>,
    ) {
        if !self.on {
            return;
        }
        for &row in rows {
            let row = row as usize;
            if row >= limit {
                self.stats.skipped += 1;
                continue;
            }
            if self.note(hint(row), table) {
                return;
            }
        }
    }

    /// The error policy. Returns true when it has just turned hinting off.
    fn note(&mut self, result: std::io::Result<()>, table: Table) -> bool {
        let e = match result {
            Ok(()) => {
                self.run = 0;
                match table {
                    Table::Embedding => self.stats.embed_rows += 1,
                    Table::Ngram => self.stats.ngram_rows += 1,
                }
                return false;
            }
            Err(e) => e,
        };
        // Every range comes from `Matrix::row_span` and the rows were checked against the
        // matrix, so a range the check refuses is an engine bug.
        debug_assert_ne!(e.kind(), std::io::ErrorKind::InvalidInput, "{e}");
        self.stats.failures += 1;
        self.run += 1;
        if !self.warned {
            self.warned = true;
            self.warnings += 1;
            tracing::warn!(
                error = %e,
                table = table.name(),
                "the OS refused a read-ahead hint for table rows; they are still read, without it"
            );
        }
        if self.run >= FAILURES_BEFORE_OFF {
            self.on = false;
            self.stats.disabled = true;
            self.warnings += 1;
            tracing::warn!(
                refusals = self.stats.failures,
                "{FAILURES_BEFORE_OFF} read-ahead hints refused in a row: table rows are read \
                 one after another from now on"
            );
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Error, ErrorKind};

    fn refused() -> std::io::Result<()> {
        Err(Error::from(ErrorKind::Other))
    }

    #[test]
    fn rows_past_the_matrix_are_skipped_and_the_rest_hinted_in_order() {
        let mut a = Advisor::new();
        let mut hinted = [usize::MAX; 8];
        let mut n = 0;
        a.advise_with(&[0, 3, 3, 9, 10, u32::MAX], 10, Table::Ngram, |row| {
            hinted[n] = row;
            n += 1;
            Ok(())
        });
        assert_eq!(&hinted[..n], &[0, 3, 3, 9]);
        let s = a.stats();
        assert_eq!((s.ngram_rows, s.embed_rows, s.skipped), (4, 0, 2));
        a.advise_with(&[1, 2], 10, Table::Embedding, |_| Ok(()));
        assert_eq!((a.stats().embed_rows, a.stats().ngram_rows), (2, 4));
    }

    #[test]
    fn a_refusal_warns_once_and_a_run_of_them_turns_hinting_off() {
        let mut a = Advisor::new();
        for _ in 0..FAILURES_BEFORE_OFF - 1 {
            assert!(!a.note(refused(), Table::Ngram));
        }
        assert_eq!((a.warnings, a.on, a.stats().disabled), (1, true, false));
        // An accepted hint ends the run.
        assert!(!a.note(Ok(()), Table::Ngram));
        for _ in 0..FAILURES_BEFORE_OFF - 1 {
            assert!(!a.note(refused(), Table::Embedding));
        }
        assert!(a.on);
        assert!(a.note(refused(), Table::Embedding));
        let s = a.stats();
        assert_eq!((a.warnings, a.on, s.disabled), (2, false, true));
        assert_eq!(
            (s.failures, s.ngram_rows),
            (2 * u64::from(FAILURES_BEFORE_OFF) - 1, 1)
        );
        // Off, nothing is hinted.
        let mut calls = 0;
        a.advise_with(&[0, 1], 10, Table::Ngram, |_| {
            calls += 1;
            Ok(())
        });
        assert_eq!(calls, 0);
    }

    #[test]
    fn a_turn_off_stops_the_batch_it_happens_in() {
        let mut a = Advisor::new();
        let rows = [0u32; 2 * FAILURES_BEFORE_OFF as usize];
        let mut calls = 0;
        a.advise_with(&rows, 10, Table::Ngram, |_| {
            calls += 1;
            refused()
        });
        assert_eq!(calls, FAILURES_BEFORE_OFF);
        assert!(a.stats().disabled);
    }

    #[test]
    fn off_hints_nothing_and_on_again_clears_the_turn_off() {
        let mut a = Advisor::new();
        a.set(false);
        a.advise_with(&[0, 1, 2], 10, Table::Ngram, |_| panic!("hinted while off"));
        assert_eq!(a.stats(), RowAdviceStats::default());
        for _ in 0..FAILURES_BEFORE_OFF {
            a.set(true);
            a.note(refused(), Table::Ngram);
        }
        // Each `set(true)` cleared the run, so it never reached the limit.
        assert!(a.on && !a.stats().disabled);
        for _ in 0..FAILURES_BEFORE_OFF {
            a.note(refused(), Table::Ngram);
        }
        assert!(!a.on && a.stats().disabled);
        a.set(true);
        assert!(a.on && !a.stats().disabled);
        a.advise_with(&[4], 10, Table::Ngram, |_| Ok(()));
        assert_eq!(a.stats().ngram_rows, 1);
    }
}
