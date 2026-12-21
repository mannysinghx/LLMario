//! Shared helpers for the integration tests: a GGUF writer, deterministic tensor bytes and
//! temporary files. Model files are generated at run time; none are stored in the repository.

#![allow(dead_code)]

use std::path::PathBuf;
use tempfile::TempDir;

/// GGUF tensor type ids used by the tests.
pub mod ggml {
    pub const F32: u32 = 0;
    pub const F16: u32 = 1;
    pub const Q4_0: u32 = 2;
    pub const Q8_0: u32 = 8;
    pub const Q4_K: u32 = 12;
}

/// GGUF metadata value type ids.
pub mod meta {
    pub const U8: u32 = 0;
    pub const I8: u32 = 1;
    pub const U16: u32 = 2;
    pub const I16: u32 = 3;
    pub const U32: u32 = 4;
    pub const I32: u32 = 5;
    pub const F32: u32 = 6;
    pub const BOOL: u32 = 7;
    pub const STRING: u32 = 8;
    pub const ARRAY: u32 = 9;
    pub const U64: u32 = 10;
    pub const I64: u32 = 11;
    pub const F64: u32 = 12;
}

/// `len` pseudo-random bytes that depend only on `seed` (xorshift64).
pub fn pattern(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// Writes `bytes` to a file in a new temporary directory. Keep the `TempDir` alive for as long
/// as the file is needed.
pub fn write_temp(name: &str, bytes: &[u8]) -> (TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("create a temporary directory");
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).expect("write the test file");
    (dir, path)
}

pub fn put_str(out: &mut Vec<u8>, s: &[u8]) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s);
}

struct Tensor {
    name: Vec<u8>,
    /// Innermost dimension first, as GGUF stores them.
    dims: Vec<u64>,
    type_id: u32,
    data: Vec<u8>,
    /// Written into the tensor info instead of the real offset, to build broken files.
    offset_override: Option<u64>,
}

/// Writes GGUF files the way llama.cpp does: metadata, tensor infos, padding, aligned data.
pub struct GgufBuilder {
    magic: [u8; 4],
    version: u32,
    alignment: u64,
    kvs: Vec<Vec<u8>>,
    tensors: Vec<Tensor>,
}

impl GgufBuilder {
    pub fn new() -> GgufBuilder {
        GgufBuilder {
            magic: *b"GGUF",
            version: 3,
            alignment: 32,
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn magic(mut self, magic: [u8; 4]) -> Self {
        self.magic = magic;
        self
    }

    pub fn version(mut self, version: u32) -> Self {
        self.version = version;
        self
    }

    /// Sets `general.alignment` and lays the data out with it.
    pub fn alignment(mut self, alignment: u32) -> Self {
        self.alignment = u64::from(alignment);
        self.u32("general.alignment", alignment)
    }

    /// A metadata pair with an already encoded value.
    pub fn kv(mut self, key: &[u8], value_type: u32, payload: &[u8]) -> Self {
        let mut kv = Vec::new();
        put_str(&mut kv, key);
        kv.extend_from_slice(&value_type.to_le_bytes());
        kv.extend_from_slice(payload);
        self.kvs.push(kv);
        self
    }

    pub fn u32(self, key: &str, v: u32) -> Self {
        self.kv(key.as_bytes(), meta::U32, &v.to_le_bytes())
    }

    pub fn u64(self, key: &str, v: u64) -> Self {
        self.kv(key.as_bytes(), meta::U64, &v.to_le_bytes())
    }

    pub fn f32(self, key: &str, v: f32) -> Self {
        self.kv(key.as_bytes(), meta::F32, &v.to_le_bytes())
    }

    pub fn str(self, key: &str, v: &str) -> Self {
        let mut payload = Vec::new();
        put_str(&mut payload, v.as_bytes());
        self.kv(key.as_bytes(), meta::STRING, &payload)
    }

    pub fn str_array(self, key: &str, items: &[String]) -> Self {
        let mut payload = Vec::new();
        payload.extend_from_slice(&meta::STRING.to_le_bytes());
        payload.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for item in items {
            put_str(&mut payload, item.as_bytes());
        }
        self.kv(key.as_bytes(), meta::ARRAY, &payload)
    }

    /// A tensor with its shape given outermost dimension first (the order the reader reports).
    pub fn tensor(self, name: &str, shape: &[u64], type_id: u32, data: Vec<u8>) -> Self {
        let dims: Vec<u64> = shape.iter().rev().copied().collect();
        self.tensor_raw(name.as_bytes(), &dims, type_id, data, None)
    }

    /// A tensor with its dimensions in GGUF order and, optionally, a wrong offset.
    pub fn tensor_raw(
        mut self,
        name: &[u8],
        dims: &[u64],
        type_id: u32,
        data: Vec<u8>,
        offset_override: Option<u64>,
    ) -> Self {
        self.tensors.push(Tensor {
            name: name.to_vec(),
            dims: dims.to_vec(),
            type_id,
            data,
            offset_override,
        });
        self
    }

    pub fn build(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.magic);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for kv in &self.kvs {
            out.extend_from_slice(kv);
        }
        let mut placements = Vec::new();
        let mut next = 0u64;
        for t in &self.tensors {
            let offset = next.next_multiple_of(self.alignment);
            placements.push(offset);
            next = offset + t.data.len() as u64;
            put_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.type_id.to_le_bytes());
            out.extend_from_slice(&t.offset_override.unwrap_or(offset).to_le_bytes());
        }
        let data_start = out.len().next_multiple_of(self.alignment as usize);
        out.resize(data_start, 0);
        for (t, offset) in self.tensors.iter().zip(placements) {
            out.resize(data_start + offset as usize, 0);
            out.extend_from_slice(&t.data);
        }
        out
    }
}
