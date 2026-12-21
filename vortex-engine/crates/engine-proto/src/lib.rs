//! Control-to-execution protocol (`CLAUDE.md` §5.2).
//!
//! The control plane (scheduler, KV bookkeeping) and the execution plane (the compute backend)
//! run on separate OS threads and talk through two [`spsc`] rings: batches go one way, results
//! come back the other. Neither side ever takes a lock, so scheduling cannot stall compute.
//!
//! Batches are recycled rather than allocated: a pool of [`ExecutionBatch`] values is created at
//! startup with [`ExecutionBatch::with_capacity`], and each travels control → execution →
//! control through the rings. Moving a batch through a ring moves three machine words per
//! vector; it never copies or allocates token data.

mod batch;
pub mod spsc;

pub use batch::{BatchRow, ExecutionBatch, ExecutionResult};
pub use spsc::{Consumer, Producer};
