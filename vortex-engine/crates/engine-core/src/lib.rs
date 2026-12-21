//! Types shared by every vortex-engine crate: the error type, alignment helpers, engine
//! configuration, model architecture configurations and the tokenizer wrapper.
//!
//! This crate sits at the bottom of the dependency graph and depends on no other engine crate.

pub mod align;
pub mod arch;
pub mod config;
pub mod error;
pub mod qwen4;
pub mod tokenizer;

pub use align::{DIRECT_IO_ALIGN, align_down, align_up, ensure_direct_io_aligned, is_aligned};
pub use arch::{GgufMetadata, ModelArch, ModelConfig, MoeConfig};
pub use config::{EngineConfig, SpeculationConfig, Watermarks};
pub use error::{EngineError, Result};
pub use qwen4::{Qwen4Config, Qwen4Mixer};
pub use tokenizer::{StreamDecoder, Tokenizer};
