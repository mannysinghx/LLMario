//! Safetensors reader.
//!
//! A safetensors file is an 8-byte little-endian header length, a JSON header that gives each
//! tensor's dtype, shape and byte range, and then the tensor data. The header is parsed and
//! validated by the `safetensors` crate (ranges must tile the data section exactly, with no
//! gaps or overlaps, and each range must match its shape and dtype); this module maps the file
//! and turns the header into [`TensorEntry`] values with absolute offsets.

use crate::{Dtype, TensorEntry, TensorView, map_file, view};
use ::safetensors::SafeTensors;
use engine_core::{EngineError, Result};
use memmap2::Mmap;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

const FORMAT: &str = "safetensors";
/// Size of the length prefix in front of the JSON header.
const PREFIX: u64 = 8;

fn bad(reason: impl Into<String>) -> EngineError {
    EngineError::format(FORMAT, reason)
}

/// A memory-mapped safetensors file.
pub struct SafetensorsFile {
    path: PathBuf,
    mmap: Mmap,
    data_offset: u64,
    metadata: BTreeMap<String, String>,
    entries: Vec<TensorEntry>,
    by_name: HashMap<String, usize>,
}

impl SafetensorsFile {
    /// Maps the file and parses its header. No tensor data is read.
    pub fn open(path: &Path) -> Result<SafetensorsFile> {
        let mmap = map_file(path, FORMAT)?;
        let (header_len, header) =
            SafeTensors::read_metadata(&mmap).map_err(|e| bad(e.to_string()))?;
        let data_offset = PREFIX + header_len as u64;
        let file_len = mmap.len() as u64;

        // `offset_keys` lists the tensor names in file order.
        let names = header.offset_keys();
        let mut entries = Vec::with_capacity(names.len());
        let mut by_name = HashMap::with_capacity(names.len());
        for name in names {
            let info = header
                .info(&name)
                .ok_or_else(|| bad(format!("tensor `{name}` is listed but has no entry")))?;
            let dtype = Dtype::from_safetensors(info.dtype).ok_or_else(|| {
                EngineError::Unsupported(format!(
                    "tensor `{name}` has safetensors dtype {:?}, which the engine does not read",
                    info.dtype
                ))
            })?;
            let shape: Vec<u64> = info.shape.iter().map(|&d| d as u64).collect();
            let (start, end) = info.data_offsets;
            // The crate has already checked these; they are checked again here because the
            // tensor views index the mapping with them.
            let len = (end as u64)
                .checked_sub(start as u64)
                .ok_or_else(|| bad(format!("tensor `{name}`: range ends before it starts")))?;
            let expected = dtype
                .layout()
                .tensor_bytes(&shape)
                .map_err(|reason| bad(format!("tensor `{name}`: {reason}")))?;
            if len != expected {
                return Err(bad(format!(
                    "tensor `{name}`: {len} bytes in the file, but shape {shape:?} of {dtype} \
                     needs {expected}"
                )));
            }
            let offset = data_offset + start as u64;
            if offset + len > file_len {
                return Err(bad(format!(
                    "tensor `{name}` ends past the end of the file ({file_len} bytes)"
                )));
            }
            by_name.insert(name.clone(), entries.len());
            entries.push(TensorEntry {
                name,
                dtype,
                shape,
                part: 0,
                offset,
                len,
            });
        }
        let metadata = header
            .metadata()
            .as_ref()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        Ok(SafetensorsFile {
            path: path.to_path_buf(),
            mmap,
            data_offset,
            metadata,
            entries,
            by_name,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Absolute offset of the data section.
    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    pub fn file_len(&self) -> u64 {
        self.mmap.len() as u64
    }

    /// The whole mapped file.
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap
    }

    /// Asks the OS to start reading bytes `offset..offset + len` of the file (a hint: what is
    /// read afterwards is the same either way). Errors: a range not inside the file
    /// (`InvalidInput`), or the OS refusing. Allocates nothing.
    pub fn will_need(&self, offset: usize, len: usize) -> std::io::Result<()> {
        crate::will_need(&self.mmap, offset, len)
    }

    /// The free-form `__metadata__` strings of the header (empty if the file has none).
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Every tensor, in file order.
    pub fn entries(&self) -> &[TensorEntry] {
        &self.entries
    }

    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let &i = self.by_name.get(name)?;
        Some(view(&self.entries[i], &self.mmap))
    }

    pub fn tensors(&self) -> impl Iterator<Item = TensorView<'_>> {
        self.entries.iter().map(|e| view(e, &self.mmap))
    }
}
