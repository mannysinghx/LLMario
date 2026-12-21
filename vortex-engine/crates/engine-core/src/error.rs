//! The engine's error type.
//!
//! Every fallible engine function returns [`Result`]. Invariant 5 of `CLAUDE.md` ("no silent
//! fallbacks") is why shader compilation and Direct-I/O alignment have their own variants: a
//! caller must be able to tell those failures apart and must never paper over them.

use std::path::{Path, PathBuf};

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EngineError {
    /// An operating-system I/O call failed. `op` is a verb phrase such as "open" or "map".
    #[error("cannot {op} {}: {source}", .path.display())]
    Io {
        op: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// A model or cache file does not follow its format. `format` names it ("GGUF",
    /// "safetensors", "config.json").
    #[error("invalid {format} file: {reason}")]
    Format {
        format: &'static str,
        reason: String,
    },

    /// A configuration value is missing, out of range or inconsistent with another.
    #[error("invalid configuration: {0}")]
    Config(String),

    #[error("tokenizer: {0}")]
    Tokenizer(String),

    /// An offset, length or buffer address is not a multiple of the alignment it needs
    /// (4 KiB for Direct I/O).
    #[error("{what} ({value}) is not aligned to {required} bytes")]
    Alignment {
        what: &'static str,
        value: u64,
        required: u64,
    },

    /// The input is well-formed but uses something the engine does not implement.
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// A GPU kernel failed to compile. Never answered by quietly running on another backend.
    #[error("shader `{kernel}` failed to compile: {log}")]
    ShaderCompile { kernel: String, log: String },

    #[error("{backend} backend: {reason}")]
    Backend {
        backend: &'static str,
        reason: String,
    },

    /// A KV tier cannot hand out a block right now: every slot is pinned by a running sequence
    /// or is part of a transfer that has not finished. This is flow control, not a fault. The
    /// caller polls the cache's I/O and retries, or preempts a sequence. The variant holds no
    /// heap data, so returning it from the decode loop allocates nothing.
    #[error("KV cache exhausted: {tier} needs {needed} more, {free} available")]
    KvExhausted {
        tier: &'static str,
        needed: u32,
        free: u32,
    },

    /// A caller broke the contract of an engine interface: a stale handle, a batch whose fields
    /// disagree, tokens committed that were never appended.
    #[error("protocol violation: {0}")]
    Protocol(String),
}

impl EngineError {
    pub fn io(op: &'static str, path: &Path, source: std::io::Error) -> Self {
        EngineError::Io {
            op,
            path: path.to_path_buf(),
            source,
        }
    }

    pub fn format(format: &'static str, reason: impl Into<String>) -> Self {
        EngineError::Format {
            format,
            reason: reason.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_name_the_failing_thing() {
        let e = EngineError::io(
            "open",
            Path::new("/models/x.gguf"),
            std::io::Error::from(std::io::ErrorKind::NotFound),
        );
        let text = e.to_string();
        assert!(text.starts_with("cannot open /models/x.gguf: "), "{text}");
        assert!(std::error::Error::source(&e).is_some());

        let e = EngineError::format("GGUF", "bad magic");
        assert_eq!(e.to_string(), "invalid GGUF file: bad magic");

        let e = EngineError::Alignment {
            what: "nvme_lba",
            value: 4097,
            required: 4096,
        };
        assert_eq!(
            e.to_string(),
            "nvme_lba (4097) is not aligned to 4096 bytes"
        );

        let e = EngineError::KvExhausted {
            tier: "tier 0",
            needed: 3,
            free: 1,
        };
        assert_eq!(
            e.to_string(),
            "KV cache exhausted: tier 0 needs 3 more, 1 available"
        );
    }

    #[test]
    fn error_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<EngineError>();
    }
}
