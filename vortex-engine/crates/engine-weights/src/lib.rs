//! Model weight files: zero-copy readers for safetensors and GGUF, the block layout of
//! quantised tensor types, and an index of Mixture-of-Experts expert slices.
//!
//! "Zero-copy" means a file is memory-mapped once and every tensor is handed out as a slice of
//! that mapping ([`TensorView::data`]). Opening a model reads only its header; weight pages are
//! faulted in by the kernel when something touches them.
//!
//! Both readers describe tensors the same way ([`TensorEntry`]): a name, a [`Dtype`], a shape
//! with the outermost dimension first, and an absolute byte range in the file. The
//! [`MoeSliceIndex`] is built from those entries and so works for either format.

pub mod dtype;
pub mod gguf;
pub mod moe;
pub mod safetensors;

pub use dtype::{Dtype, QuantLayout};
pub use gguf::{GgufFile, MetaValue};
pub use moe::{ExpertProj, ExpertSlice, MoeSliceIndex};
pub use safetensors::SafetensorsFile;

use engine_core::{EngineError, Result};
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

/// Where a tensor lives in its file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: Dtype,
    /// Dimensions, outermost first (the safetensors and NumPy order). GGUF stores them innermost
    /// first; the GGUF reader reverses them.
    pub shape: Vec<u64>,
    /// Which file of a split set holds the tensor: 0 for a model in one file.
    pub part: u32,
    /// Absolute offset of the first byte in that file.
    pub offset: u64,
    /// Length in bytes.
    pub len: u64,
}

impl TensorEntry {
    /// Number of elements (1 for a scalar).
    pub fn num_elements(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// A tensor's description together with its bytes, borrowed from the file's mapping.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub name: &'a str,
    pub dtype: Dtype,
    pub shape: &'a [u64],
    /// Little-endian tensor bytes: a slice of the memory-mapped file, not a copy.
    pub data: &'a [u8],
    /// Which file of a split set `data` is in: 0 for a model in one file.
    pub part: u32,
    /// Absolute offset of `data` in that file.
    pub file_offset: u64,
}

/// Builds the view for `entry` over `mapping`, the mapping of the file (or part) that holds it.
/// Readers validate every entry against its mapping's length when they open a file, so the slice
/// is always in range.
fn view<'a>(entry: &'a TensorEntry, mapping: &'a [u8]) -> TensorView<'a> {
    let start = entry.offset as usize;
    TensorView {
        name: &entry.name,
        dtype: entry.dtype,
        shape: &entry.shape,
        data: &mapping[start..start + entry.len as usize],
        part: entry.part,
        file_offset: entry.offset,
    }
}

/// Maps `path` read-only. `format` names the file type in errors.
fn map_file(path: &Path, format: &'static str) -> Result<Mmap> {
    let file = File::open(path).map_err(|e| EngineError::io("open", path, e))?;
    let len = file
        .metadata()
        .map_err(|e| EngineError::io("stat", path, e))?
        .len();
    if len == 0 {
        return Err(EngineError::format(format, "the file is empty"));
    }
    // SAFETY: the mapping is read-only and private, and it is only ever read through `&[u8]`.
    // The one hazard of mapping a file is another process truncating or rewriting it while it is
    // mapped: a rewrite yields changed tensor bytes (never undefined behaviour, since every byte
    // pattern is a valid `u8`), and a truncation raises SIGBUS on access, which ends the process
    // rather than corrupting it. Model files are not modified while a model is loaded.
    unsafe { Mmap::map(&file) }.map_err(|e| EngineError::io("map", path, e))
}
