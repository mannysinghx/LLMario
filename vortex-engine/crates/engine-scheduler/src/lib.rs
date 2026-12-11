//! Scheduler: continuous batching, chunked prefill and n-gram speculation (`CLAUDE.md` §7,
//! Phase 4).
//!
//! - [`GenerationRequest`] and [`TokenStream`]: a prompt in, token ids out.
//! - [`Scheduler`]: decides what each batch computes. It owns the KV cache and is driven by one
//!   thread; it does not touch the backend.

mod request;
mod scheduler;

pub use request::{
    Failure, FinishReason, GenerationRequest, Sampling, StreamEvent, TokenStream, Usage, Waker,
};
pub use scheduler::{Job, RowSampling, Scheduler, SchedulerStats};
