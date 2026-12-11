//! Scheduler: continuous batching, chunked prefill and n-gram speculation (`CLAUDE.md` §7,
//! Phase 4).
//!
//! - [`GenerationRequest`] and [`TokenStream`]: a prompt in, token ids out.
//! - [`Scheduler`]: decides what each batch computes. It owns the KV cache and is driven by one
//!   thread; it does not touch the backend.
//! - [`Engine`]: the scheduler on a control thread and the backend on an execution thread, with
//!   two lock-free rings between them. [`EngineHandle`] is what the server holds.
//! - [`Sampler`]: temperature and top-p sampling, run on the execution thread.
//! - [`launch`]: from a model file to a running engine.

mod engine;
mod launch;
mod request;
mod sampler;
mod scheduler;

pub use engine::{Engine, EngineHandle, EngineMetrics, ShutdownReport};
/// The element type of stored keys and values, for [`LaunchOptions::kv_dtype`].
pub use engine_backend::KvDtype;
pub use engine_kv::io::IoEngineKind;
pub use launch::{
    BackendChoice, DEFAULT_KV_MEMORY_CAP, EngineInfo, LaunchOptions, Launched, launch,
};
pub use request::{
    Failure, FinishReason, GenerationRequest, Sampling, StreamEvent, TokenStream, Usage, Waker,
};
pub use sampler::Sampler;
pub use scheduler::{Job, RowSampling, Scheduler, SchedulerStats};
