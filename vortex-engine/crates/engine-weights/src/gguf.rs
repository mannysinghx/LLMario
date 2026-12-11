//! GGUF reader (format: `ggml/docs/gguf.md`, MIT).
//!
//! Layout, all little-endian: the magic `GGUF`, a `u32` version, a `u64` tensor count, a `u64`
//! metadata count, the metadata key/value pairs, the tensor infos (name, dimensions, type,
//! offset), padding to `general.alignment` (32 unless the metadata says otherwise), then the
//! tensor data. A tensor info's offset is relative to the start of the data section.
//!
//! Ported from this repository's existing reader (`crates/engine/formats/src/gguf.rs`), with two
//! differences: tensor shapes are reported outermost dimension first, and a split set
//! (`split.count` > 1) is refused instead of opened, because nothing in this engine reads one
//! yet.

use crate::{Dtype, TensorEntry, TensorView, map_file, view};
use engine_core::{EngineError, GgufMetadata, Result};
use memmap2::Mmap;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

const FORMAT: &str = "GGUF";
const MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
/// Caps on a single string or array and on the header counts, so that a corrupt header cannot
/// make the reader allocate without bound.
const MAX_STRING: u64 = 1 << 28;
const MAX_ARRAY: u64 = 1 << 26;
const MAX_COUNT: u64 = 1 << 20;
/// `GGML_MAX_DIMS`.
const MAX_DIMS: u32 = 4;

fn bad(reason: impl Into<String>) -> EngineError {
    EngineError::format(FORMAT, reason)
}

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    /// Any integer type, if the value is not negative.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetaValue::U8(v) => Some(v.into()),
            MetaValue::U16(v) => Some(v.into()),
            MetaValue::U32(v) => Some(v.into()),
            MetaValue::U64(v) => Some(v),
            MetaValue::I8(v) => u64::try_from(v).ok(),
            MetaValue::I16(v) => u64::try_from(v).ok(),
            MetaValue::I32(v) => u64::try_from(v).ok(),
            MetaValue::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Any integer type, if the value fits.
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            MetaValue::U8(v) => Some(v.into()),
            MetaValue::U16(v) => Some(v.into()),
            MetaValue::U32(v) => Some(v.into()),
            MetaValue::U64(v) => i64::try_from(v).ok(),
            MetaValue::I8(v) => Some(v.into()),
            MetaValue::I16(v) => Some(v.into()),
            MetaValue::I32(v) => Some(v.into()),
            MetaValue::I64(v) => Some(v),
            _ => None,
        }
    }

    /// A float, or an integer converted to one.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            MetaValue::F32(v) => Some(v.into()),
            MetaValue::F64(v) => Some(v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            MetaValue::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&end| end <= self.buf.len())
            .ok_or_else(|| bad("the header is truncated"))?;
        let bytes = &self.buf[self.pos..end];
        self.pos = end;
        Ok(bytes)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn string_bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.u64()?;
        if len > MAX_STRING {
            return Err(bad(format!("a string of {len} bytes")));
        }
        self.take(len as usize)
    }

    /// A metadata key or tensor name: must be valid UTF-8.
    fn name(&mut self, what: &str) -> Result<String> {
        let bytes = self.string_bytes()?;
        match std::str::from_utf8(bytes) {
            Ok(s) => Ok(s.to_owned()),
            Err(_) => Err(bad(format!("a {what} is not valid UTF-8"))),
        }
    }

    fn value(&mut self, ty: u32) -> Result<MetaValue> {
        Ok(match ty {
            0 => MetaValue::U8(self.u8()?),
            1 => MetaValue::I8(i8::from_le_bytes(self.array()?)),
            2 => MetaValue::U16(u16::from_le_bytes(self.array()?)),
            3 => MetaValue::I16(i16::from_le_bytes(self.array()?)),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(i32::from_le_bytes(self.array()?)),
            6 => MetaValue::F32(f32::from_le_bytes(self.array()?)),
            7 => MetaValue::Bool(self.u8()? != 0),
            // String values are converted lossily on purpose: a vocabulary holds tokens that
            // are fragments of multi-byte characters and so are not valid UTF-8 on their own.
            8 => MetaValue::Str(String::from_utf8_lossy(self.string_bytes()?).into_owned()),
            9 => {
                let elem_ty = self.u32()?;
                // An array of arrays would recurse once per level, and nothing would stop a
                // crafted file from nesting until the stack overflows. No model metadata uses
                // them, and llama.cpp does not read them either.
                if elem_ty == 9 {
                    return Err(bad("nested metadata arrays are not supported"));
                }
                let len = self.u64()?;
                if len > MAX_ARRAY {
                    return Err(bad(format!("a metadata array of {len} items")));
                }
                // Capacity is capped: `len` is untrusted until that many items have been read.
                let mut items = Vec::with_capacity(len.min(1 << 16) as usize);
                for _ in 0..len {
                    items.push(self.value(elem_ty)?);
                }
                MetaValue::Array(items)
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(i64::from_le_bytes(self.array()?)),
            12 => MetaValue::F64(f64::from_le_bytes(self.array()?)),
            other => return Err(bad(format!("unknown metadata value type {other}"))),
        })
    }
}

/// A tensor info as stored: the offset is relative to the data section.
struct RawTensor {
    name: String,
    dtype: Dtype,
    /// Outermost dimension first.
    shape: Vec<u64>,
    rel_offset: u64,
    len: u64,
}

struct Header {
    version: u32,
    alignment: u64,
    metadata: BTreeMap<String, MetaValue>,
    tensors: Vec<RawTensor>,
    /// Absolute offset of the data section.
    data_offset: u64,
}

/// Parses a GGUF header. The tensor data need not be in `buf`; tensor ranges are checked against
/// the file length by the caller.
fn parse_header(buf: &[u8]) -> Result<Header> {
    let mut r = Reader { buf, pos: 0 };
    if r.take(4)? != MAGIC {
        return Err(bad("not a GGUF file (bad magic)"));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(EngineError::Unsupported(format!(
            "GGUF version {version} (versions 2 and 3 are read)"
        )));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    if n_tensors > MAX_COUNT || n_kv > MAX_COUNT {
        return Err(bad(format!(
            "implausible header counts ({n_tensors} tensors, {n_kv} metadata entries)"
        )));
    }

    let mut metadata = BTreeMap::new();
    for _ in 0..n_kv {
        let key = r.name("metadata key")?;
        let ty = r.u32()?;
        let value = r.value(ty)?;
        if metadata.insert(key.clone(), value).is_some() {
            return Err(bad(format!("duplicate metadata key `{key}`")));
        }
    }
    let alignment = match metadata.get("general.alignment") {
        None => DEFAULT_ALIGNMENT,
        Some(v) => v
            .as_u64()
            .filter(|a| a.is_power_of_two())
            .ok_or_else(|| bad("`general.alignment` is not a power of two"))?,
    };

    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = r.name("tensor name")?;
        let n_dims = r.u32()?;
        if n_dims == 0 || n_dims > MAX_DIMS {
            return Err(bad(format!("tensor `{name}` has {n_dims} dimensions")));
        }
        let mut shape = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            shape.push(r.u64()?);
        }
        // GGUF lists the innermost (fastest-varying) dimension first.
        shape.reverse();
        let type_id = r.u32()?;
        let rel_offset = r.u64()?;
        let dtype = Dtype::from_ggml_id(type_id).ok_or_else(|| {
            EngineError::Unsupported(format!(
                "tensor `{name}` has unknown GGUF type id {type_id}"
            ))
        })?;
        let len = dtype
            .layout()
            .tensor_bytes(&shape)
            .map_err(|reason| bad(format!("tensor `{name}` ({dtype}): {reason}")))?;
        if rel_offset % alignment != 0 {
            return Err(bad(format!(
                "tensor `{name}`: offset {rel_offset} is not aligned to {alignment}"
            )));
        }
        tensors.push(RawTensor {
            name,
            dtype,
            shape,
            rel_offset,
            len,
        });
    }
    let data_offset = (r.pos as u64).div_ceil(alignment) * alignment;
    Ok(Header {
        version,
        alignment,
        metadata,
        tensors,
        data_offset,
    })
}

/// A memory-mapped GGUF model file.
pub struct GgufFile {
    path: PathBuf,
    mmap: Mmap,
    version: u32,
    alignment: u64,
    data_offset: u64,
    metadata: BTreeMap<String, MetaValue>,
    entries: Vec<TensorEntry>,
    by_name: HashMap<String, usize>,
}

impl GgufFile {
    /// Maps the file and parses its header. No tensor data is read.
    pub fn open(path: &Path) -> Result<GgufFile> {
        let mmap = map_file(path, FORMAT)?;
        let header = parse_header(&mmap)?;
        let split_count = header
            .metadata
            .get("split.count")
            .and_then(MetaValue::as_u64);
        if split_count.is_some_and(|n| n > 1) {
            return Err(EngineError::Unsupported(format!(
                "{} is one part of a split GGUF set; split sets are not read yet",
                path.display()
            )));
        }

        let file_len = mmap.len() as u64;
        let mut entries = Vec::with_capacity(header.tensors.len());
        let mut by_name = HashMap::with_capacity(header.tensors.len());
        for t in header.tensors {
            let offset = header.data_offset.checked_add(t.rel_offset);
            let end = offset.and_then(|o| o.checked_add(t.len));
            let (Some(offset), Some(end)) = (offset, end) else {
                return Err(bad(format!("tensor `{}`: offset overflows", t.name)));
            };
            if end > file_len {
                return Err(bad(format!(
                    "tensor `{}` ends at byte {end}, past the end of the file ({file_len} bytes)",
                    t.name
                )));
            }
            if by_name.insert(t.name.clone(), entries.len()).is_some() {
                return Err(bad(format!("duplicate tensor `{}`", t.name)));
            }
            entries.push(TensorEntry {
                name: t.name,
                dtype: t.dtype,
                shape: t.shape,
                offset,
                len: t.len,
            });
        }
        Ok(GgufFile {
            path: path.to_path_buf(),
            mmap,
            version: header.version,
            alignment: header.alignment,
            data_offset: header.data_offset,
            metadata: header.metadata,
            entries,
            by_name,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    /// Alignment of tensor data within the data section, in bytes.
    pub fn alignment(&self) -> u64 {
        self.alignment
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

    pub fn metadata(&self) -> &BTreeMap<String, MetaValue> {
        &self.metadata
    }

    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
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

impl GgufMetadata for GgufFile {
    fn meta_str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    fn meta_u64(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_u64()
    }

    fn meta_f64(&self, key: &str) -> Option<f64> {
        self.get(key)?.as_f64()
    }

    fn meta_array_len(&self, key: &str) -> Option<usize> {
        Some(self.get(key)?.as_array()?.len())
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meta_value_conversions() {
        assert_eq!(MetaValue::U8(7).as_u64(), Some(7));
        assert_eq!(MetaValue::I32(-1).as_u64(), None);
        assert_eq!(MetaValue::I32(-1).as_i64(), Some(-1));
        assert_eq!(MetaValue::I64(5).as_u64(), Some(5));
        assert_eq!(MetaValue::U64(u64::MAX).as_i64(), None);
        assert_eq!(MetaValue::U64(u64::MAX).as_u64(), Some(u64::MAX));
        assert_eq!(MetaValue::F32(0.5).as_f64(), Some(0.5));
        assert_eq!(MetaValue::U16(3).as_f64(), Some(3.0));
        assert_eq!(MetaValue::F32(1.0).as_u64(), None);
        assert_eq!(MetaValue::Bool(true).as_bool(), Some(true));
        assert_eq!(MetaValue::Bool(true).as_u64(), None);
        assert_eq!(MetaValue::Str("x".into()).as_str(), Some("x"));
        assert_eq!(MetaValue::Str("x".into()).as_f64(), None);
        let array = MetaValue::Array(vec![MetaValue::U8(1), MetaValue::U8(2)]);
        assert_eq!(array.as_array().map(<[_]>::len), Some(2));
        assert!(MetaValue::U8(1).as_array().is_none());
    }

    #[test]
    fn empty_header_parses() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        let h = parse_header(&buf).unwrap();
        assert_eq!((h.version, h.alignment), (3, 32));
        assert!(h.metadata.is_empty() && h.tensors.is_empty());
        // 24 header bytes round up to the next multiple of 32.
        assert_eq!(h.data_offset, 32);
    }

    #[test]
    fn every_truncation_of_a_header_is_an_error_not_a_panic() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        // One metadata pair: "k" = array of two u16.
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.push(b'k');
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&[1, 0, 2, 0]);
        // One tensor: "t", dims [4], f32, offset 0.
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.push(b't');
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        let full = parse_header(&buf).unwrap();
        assert_eq!(full.tensors.len(), 1);
        assert_eq!(full.tensors[0].len, 16);
        for cut in 0..buf.len() {
            assert!(parse_header(&buf[..cut]).is_err(), "cut at {cut}");
        }
    }
}
