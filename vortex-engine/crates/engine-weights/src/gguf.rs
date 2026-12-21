//! GGUF reader (format: `ggml/docs/gguf.md`, MIT).
//!
//! Layout, all little-endian: the magic `GGUF`, a `u32` version, a `u64` tensor count, a `u64`
//! metadata count, the metadata key/value pairs, the tensor infos (name, dimensions, type,
//! offset), padding to `general.alignment` (32 unless the metadata says otherwise), then the
//! tensor data. A tensor info's offset is relative to the start of the data section.
//!
//! Ported from this repository's existing reader (`crates/engine/formats/src/gguf.rs`), with
//! tensor shapes reported outermost dimension first.
//!
//! # Split sets
//!
//! llama.cpp's `llama-gguf-split` cuts a large model into parts named
//! `<prefix>-00001-of-0000N.gguf` … `<prefix>-0000N-of-0000N.gguf`. Every part is a complete GGUF
//! file with its own header and data section. The first part carries all the metadata. Each part
//! has `split.no` (its index, from 0), `split.count` (N), and in the first,
//! `split.tensors.count` (the tensors of all parts together). [`GgufFile::open`] on the first
//! part opens the whole set: it finds the other parts by name, maps each one, and checks that
//! the numbering, the counts and the tensor names agree. Every tensor records which part holds
//! it ([`TensorEntry::part`]). Opening another part than the first is an error that names the
//! first.

use crate::{Dtype, TensorEntry, TensorView, map_file, view};
use engine_core::{EngineError, GgufMetadata, Result};
use memmap2::Mmap;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// Most parts a split set may have: llama.cpp numbers them with five digits.
const MAX_SPLIT_PARTS: u64 = 99_999;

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

/// One mapped file of a model: the whole model, or one part of a split set.
struct Part {
    path: PathBuf,
    mmap: Mmap,
    alignment: u64,
    data_offset: u64,
}

/// A memory-mapped GGUF model: one file, or every part of a split set.
pub struct GgufFile {
    /// Part 0 is the file that was opened and holds the metadata.
    parts: Vec<Part>,
    version: u32,
    metadata: BTreeMap<String, MetaValue>,
    entries: Vec<TensorEntry>,
    by_name: HashMap<String, usize>,
}

/// A split-set key of part `path`, as an integer.
fn split_key(header: &Header, key: &str, path: &Path) -> Result<Option<u64>> {
    match header.metadata.get(key) {
        None => Ok(None),
        Some(v) => v.as_u64().map(Some).ok_or_else(|| {
            bad(format!(
                "{}: `{key}` is not a non-negative integer",
                path.display()
            ))
        }),
    }
}

/// The paths of every part of the split set whose first part is `first`, in order. The name must
/// follow llama.cpp's pattern, `<prefix>-00001-of-<count>.gguf` with five-digit numbers.
fn part_paths(first: &Path, count: u64) -> Result<Vec<PathBuf>> {
    let name = first.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let expected_tail = format!("-00001-of-{count:05}.gguf");
    let Some(prefix) = name.strip_suffix(&expected_tail) else {
        return Err(EngineError::Unsupported(format!(
            "{} is the first part of a split set of {count}, but its name does not end in \
             `{expected_tail}`, so the other parts cannot be found",
            first.display()
        )));
    };
    let dir = first.parent().unwrap_or(Path::new(""));
    Ok((1..=count)
        .map(|i| dir.join(format!("{prefix}-{i:05}-of-{count:05}.gguf")))
        .collect())
}

impl GgufFile {
    /// Maps the file and parses its header, and for the first part of a split set, every other
    /// part too. No tensor data is read.
    pub fn open(path: &Path) -> Result<GgufFile> {
        let mmap = map_file(path, FORMAT)?;
        let header = parse_header(&mmap)?;
        let count = split_key(&header, "split.count", path)?.unwrap_or(1);
        if count == 0 || count > MAX_SPLIT_PARTS {
            return Err(bad(format!("{}: `split.count` = {count}", path.display())));
        }
        let number = split_key(&header, "split.no", path)?.unwrap_or(0);
        if number >= count {
            return Err(bad(format!(
                "{}: `split.no` = {number}, but `split.count` = {count}",
                path.display()
            )));
        }
        if number != 0 {
            let first = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| {
                    let tail = format!("-{:05}-of-{count:05}.gguf", number + 1);
                    n.strip_suffix(&tail)
                        .map(|prefix| format!("{prefix}-00001-of-{count:05}.gguf"))
                })
                .unwrap_or_else(|| "the part with `split.no` = 0".to_owned());
            return Err(EngineError::Unsupported(format!(
                "{} is part {} of a split set of {count}; open the first part, {first}",
                path.display(),
                number + 1
            )));
        }

        let mut set = GgufFile {
            parts: Vec::with_capacity(count as usize),
            version: header.version,
            metadata: BTreeMap::new(),
            entries: Vec::with_capacity(header.tensors.len()),
            by_name: HashMap::with_capacity(header.tensors.len()),
        };
        if count == 1 {
            set.add_part(path.to_path_buf(), mmap, header)?;
            return Ok(set);
        }

        let declared = split_key(&header, "split.tensors.count", path)?.ok_or_else(|| {
            bad(format!(
                "{} is the first part of a split set of {count} but has no \
                 `split.tensors.count`",
                path.display()
            ))
        })?;
        let paths = part_paths(path, count)?;
        set.add_part(path.to_path_buf(), mmap, header)?;
        for (i, part_path) in paths.into_iter().enumerate().skip(1) {
            if !part_path.exists() {
                return Err(EngineError::Unsupported(format!(
                    "part {} of {count} of the split set is missing: {}",
                    i + 1,
                    part_path.display()
                )));
            }
            let part_map = map_file(&part_path, FORMAT)?;
            let part_header = parse_header(&part_map)?;
            let part_count = split_key(&part_header, "split.count", &part_path)?;
            let part_number = split_key(&part_header, "split.no", &part_path)?;
            if part_count != Some(count) || part_number != Some(i as u64) {
                return Err(bad(format!(
                    "{} should be part {} of {count} (`split.no` = {i}, `split.count` = \
                     {count}), but says `split.no` = {part_number:?}, `split.count` = \
                     {part_count:?}",
                    part_path.display(),
                    i + 1
                )));
            }
            set.add_part(part_path, part_map, part_header)?;
        }
        if set.entries.len() as u64 != declared {
            return Err(bad(format!(
                "{}: `split.tensors.count` = {declared}, but the {count} parts hold {} tensors",
                path.display(),
                set.entries.len()
            )));
        }
        Ok(set)
    }

    /// Adds one mapped file and its tensors. The first part's metadata becomes the model's.
    fn add_part(&mut self, path: PathBuf, mmap: Mmap, header: Header) -> Result<()> {
        let part = self.parts.len() as u32;
        let file_len = mmap.len() as u64;
        for t in header.tensors {
            let offset = header.data_offset.checked_add(t.rel_offset);
            let end = offset.and_then(|o| o.checked_add(t.len));
            let (Some(offset), Some(end)) = (offset, end) else {
                return Err(bad(format!("tensor `{}`: offset overflows", t.name)));
            };
            if end > file_len {
                return Err(bad(format!(
                    "tensor `{}` ends at byte {end}, past the end of the file {} ({file_len} bytes)",
                    t.name,
                    path.display()
                )));
            }
            if self
                .by_name
                .insert(t.name.clone(), self.entries.len())
                .is_some()
            {
                return Err(bad(format!("duplicate tensor `{}`", t.name)));
            }
            self.entries.push(TensorEntry {
                name: t.name,
                dtype: t.dtype,
                shape: t.shape,
                part,
                offset,
                len: t.len,
            });
        }
        if part == 0 {
            self.metadata = header.metadata;
        }
        self.parts.push(Part {
            path,
            mmap,
            alignment: header.alignment,
            data_offset: header.data_offset,
        });
        Ok(())
    }

    /// The file that was opened (the first part of a split set).
    pub fn path(&self) -> &Path {
        &self.parts[0].path
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    /// Alignment of tensor data within the first part's data section, in bytes.
    pub fn alignment(&self) -> u64 {
        self.parts[0].alignment
    }

    /// Absolute offset of the first part's data section.
    pub fn data_offset(&self) -> u64 {
        self.parts[0].data_offset
    }

    /// Length of the first part.
    pub fn file_len(&self) -> u64 {
        self.parts[0].mmap.len() as u64
    }

    /// The whole mapped first part. For a model in one file, that is the whole model, and
    /// [`TensorEntry::offset`] indexes it. For a split set, a tensor's bytes are in the part
    /// [`TensorEntry::part`] names: use [`GgufFile::part_bytes`] or [`TensorView::data`].
    pub fn as_bytes(&self) -> &[u8] {
        &self.parts[0].mmap
    }

    /// Number of files: 1, or the parts of a split set.
    pub fn part_count(&self) -> usize {
        self.parts.len()
    }

    /// The path of part `part`. `None` if out of range.
    pub fn part_path(&self, part: usize) -> Option<&Path> {
        self.parts.get(part).map(|p| p.path.as_path())
    }

    /// The whole mapped part `part`. `None` if out of range.
    pub fn part_bytes(&self, part: usize) -> Option<&[u8]> {
        self.parts.get(part).map(|p| &p.mmap[..])
    }

    /// Asks the OS to start reading bytes `offset..offset + len` of part `part` (a hint: what
    /// is read afterwards is the same either way). Errors: no such part or a range not inside
    /// it (`InvalidInput`), or the OS refusing. Allocates nothing.
    pub fn will_need(&self, part: usize, offset: usize, len: usize) -> std::io::Result<()> {
        let p = self
            .parts
            .get(part)
            .ok_or(std::io::ErrorKind::InvalidInput)?;
        crate::will_need(&p.mmap, offset, len)
    }

    /// Total bytes of every part.
    pub fn total_len(&self) -> u64 {
        self.parts.iter().map(|p| p.mmap.len() as u64).sum()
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
        Some(self.view(&self.entries[i]))
    }

    pub fn tensors(&self) -> impl Iterator<Item = TensorView<'_>> {
        self.entries.iter().map(|e| self.view(e))
    }

    fn view<'a>(&'a self, entry: &'a TensorEntry) -> TensorView<'a> {
        view(entry, &self.parts[entry.part as usize].mmap)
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

    fn meta_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        self.get(key)?
            .as_array()?
            .iter()
            .map(MetaValue::as_u64)
            .collect()
    }

    fn meta_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        self.get(key)?
            .as_array()?
            .iter()
            .map(MetaValue::as_bool)
            .collect()
    }

    fn meta_str_array(&self, key: &str) -> Option<Vec<&str>> {
        self.get(key)?
            .as_array()?
            .iter()
            .map(MetaValue::as_str)
            .collect()
    }

    fn meta_bool(&self, key: &str) -> Option<bool> {
        self.get(key)?.as_bool()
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
