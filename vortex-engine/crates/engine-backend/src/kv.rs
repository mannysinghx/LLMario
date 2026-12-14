//! What is inside a KV block, and the host-memory KV pool.
//!
//! `engine-kv` moves blocks between tiers without looking inside them. This module fixes their
//! contents, which every backend must agree on because a block written by one kernel is read by
//! another, possibly after a trip through the NVMe tier.
//!
//! # Block layout
//!
//! A block holds the keys and values of `B` consecutive tokens (`B` = 16 or 32) for every layer:
//!
//! ```text
//! layer 0 keys | layer 0 values | layer 1 keys | layer 1 values | ...
//! ```
//!
//! Each of those regions is `B` tokens of `kv_heads * head_dim` elements, token after token, and
//! within a token head after head. Keys are stored after the rotary embedding is applied.
//! Elements are little-endian half floats by default, or `f32`.
//!
//! A model with a sparse-attention indexer (Qwen4) adds, after those regions, one region per
//! indexed layer:
//!
//! ```text
//! raw keys: B tokens of index_dim | pooled keys: B / index_pool groups of index_dim
//! ```
//!
//! A raw key is the indexer's key projection of a token, with no norm and no rotation. A pooled
//! key belongs to a group of `index_pool` consecutive positions (which never straddles a block):
//! the mean of its raw keys as stored, normed and rotated to the group's first position. It is
//! written once the group is complete. Elements are of the same type as the keys and values.
//!
//! A slot of the pool is a block rounded up to 4 KiB (`engine_kv::slot_bytes_for`), so that the
//! NVMe tier can read and write it with Direct I/O.

use engine_core::{EngineError, ModelConfig, Result};
use engine_kv::{POOL_ALIGN, Tier0Store, slot_bytes_for};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;
use std::sync::Arc;

/// The element type of stored keys and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvDtype {
    F16,
    F32,
}

impl KvDtype {
    pub const fn bytes(self) -> usize {
        match self {
            KvDtype::F16 => 2,
            KvDtype::F32 => 4,
        }
    }

    /// The tag that goes into the prefix hash (`engine_kv::HashDomain`), so blocks of different
    /// element types never share.
    pub const fn hash_tag(self) -> u8 {
        match self {
            KvDtype::F16 => 1,
            KvDtype::F32 => 2,
        }
    }
}

/// The geometry of a KV block for one model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvLayout {
    pub block_tokens: u32,
    pub layers: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub dtype: KvDtype,
    /// Layers whose indexer keys the block holds (0 for a model without an indexer).
    pub index_layers: u32,
    /// Elements of one indexer key.
    pub index_dim: u32,
    /// Tokens per pooled indexer key; it divides `block_tokens`.
    pub index_pool: u32,
}

impl KvLayout {
    pub fn for_model(config: &ModelConfig, block_tokens: u32, dtype: KvDtype) -> Result<KvLayout> {
        if block_tokens != 16 && block_tokens != 32 {
            return Err(EngineError::Config(format!(
                "KV blocks hold 16 or 32 tokens, not {block_tokens}"
            )));
        }
        let (index_layers, index_dim, index_pool) = match &config.qwen4 {
            Some(q) if q.indexed_layers() > 0 => {
                let pool = q.indexer.pool;
                if pool == 0 || block_tokens % pool != 0 {
                    return Err(EngineError::Config(format!(
                        "the indexer pools keys of {pool} tokens, which does not divide a KV \
                         block of {block_tokens}"
                    )));
                }
                (q.indexed_layers(), q.indexer.head_dim, pool)
            }
            _ => (0, 0, 0),
        };
        Ok(KvLayout {
            block_tokens,
            layers: config.kv_layers(),
            kv_heads: config.num_kv_heads,
            head_dim: config.head_dim(),
            dtype,
            index_layers,
            index_dim,
            index_pool,
        })
    }

    /// Elements of one token's keys (or values) in one layer.
    pub const fn token_elems(&self) -> usize {
        (self.kv_heads * self.head_dim) as usize
    }

    /// Bytes of one token's keys (or values) in one layer.
    pub const fn token_bytes(&self) -> usize {
        self.token_elems() * self.dtype.bytes()
    }

    /// Bytes of one region: one layer's keys (or values) for a whole block.
    pub const fn region_bytes(&self) -> usize {
        self.block_tokens as usize * self.token_bytes()
    }

    /// Bytes of a block's keys and values, without the indexer keys.
    pub const fn kv_bytes(&self) -> usize {
        self.layers as usize * 2 * self.region_bytes()
    }

    /// Bytes of one indexer key.
    pub const fn index_key_bytes(&self) -> usize {
        self.index_dim as usize * self.dtype.bytes()
    }

    /// Pooled keys in a block.
    pub const fn index_groups(&self) -> usize {
        match self.block_tokens.checked_div(self.index_pool) {
            Some(groups) => groups as usize,
            None => 0,
        }
    }

    /// Bytes of one indexed layer's raw and pooled keys for a whole block.
    pub const fn index_region_bytes(&self) -> usize {
        (self.block_tokens as usize + self.index_groups()) * self.index_key_bytes()
    }

    /// Bytes of data in a block: keys and values, then indexer keys.
    pub const fn block_bytes(&self) -> usize {
        self.kv_bytes() + self.index_layers as usize * self.index_region_bytes()
    }

    /// Offset in a block of the raw indexer key of token `token` in indexed layer `layer`.
    pub const fn index_raw_offset(&self, layer: usize, token: usize) -> usize {
        self.kv_bytes() + layer * self.index_region_bytes() + token * self.index_key_bytes()
    }

    /// Offset in a block of the pooled indexer key of group `group` (0-based within the block)
    /// in indexed layer `layer`.
    pub const fn index_pool_offset(&self, layer: usize, group: usize) -> usize {
        self.index_raw_offset(layer, self.block_tokens as usize) + group * self.index_key_bytes()
    }

    /// Offset in a block of the keys of token `token` (0-based within the block) in `layer`.
    pub const fn key_offset(&self, layer: usize, token: usize) -> usize {
        layer * 2 * self.region_bytes() + token * self.token_bytes()
    }

    /// Offset in a block of the values of token `token` in `layer`.
    pub const fn value_offset(&self, layer: usize, token: usize) -> usize {
        (layer * 2 + 1) * self.region_bytes() + token * self.token_bytes()
    }
}

struct PoolMemory {
    base: NonNull<u8>,
    layout: Layout,
    slot_bytes: usize,
    slots: u32,
}

// SAFETY: the memory is an owned heap allocation with no thread affinity. Concurrent access to
// the same bytes is excluded by the protocol described on `SharedPool`, and every access is a
// raw pointer copy, so no reference to the shared bytes outlives a single call.
unsafe impl Send for PoolMemory {}
// SAFETY: as above.
unsafe impl Sync for PoolMemory {}

impl Drop for PoolMemory {
    fn drop(&mut self) {
        // SAFETY: `base` was returned by `alloc_zeroed` with this layout and is freed once.
        unsafe { dealloc(self.base.as_ptr(), self.layout) };
    }
}

/// A KV pool in host memory, shared between a backend (which computes into it) and the cache's
/// tier-0 store (which moves blocks in and out).
///
/// The memory is zero-initialised, aligned to 16 KiB (Apple Silicon's page size, a multiple of
/// the 4 KiB Direct-I/O alignment) and a whole number of 16 KiB pages long, so a GPU that shares
/// memory with the host can wrap it without copying.
///
/// # Who may touch a slot
///
/// The pool is plain shared memory and all access goes through raw pointers; nothing here stops
/// two users from touching the same bytes. The rule that makes it sound is the engine's
/// protocol: while a batch is executing, the cache does not move, copy or restore any block
/// named in that batch's block tables or slot mapping. `engine-kv` guarantees the other half: a
/// block pinned by a sequence is never evicted or overwritten.
#[derive(Clone)]
pub struct SharedPool {
    mem: Arc<PoolMemory>,
}

impl SharedPool {
    /// A pool of `slots` slots for blocks of `block_bytes` bytes.
    pub fn new(slots: u32, block_bytes: usize) -> Result<SharedPool> {
        let slot_bytes = slot_bytes_for(block_bytes)?;
        let total = slot_bytes
            .checked_mul(slots as usize)
            .and_then(|bytes| bytes.checked_next_multiple_of(POOL_ALIGN))
            .filter(|&bytes| bytes <= isize::MAX as usize - POOL_ALIGN)
            .ok_or_else(|| {
                EngineError::Config(format!(
                    "a KV pool of {slots} slots of {slot_bytes} bytes is too large"
                ))
            })?;
        if total == 0 {
            return Err(EngineError::Config(
                "a KV pool needs at least one slot".to_owned(),
            ));
        }
        let layout = Layout::from_size_align(total, POOL_ALIGN).map_err(|e| {
            EngineError::Config(format!(
                "a KV pool of {total} bytes cannot be laid out: {e}"
            ))
        })?;
        // SAFETY: `layout` has a non-zero size.
        let base =
            NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or_else(|| EngineError::Backend {
                backend: "KV pool",
                reason: format!("out of memory allocating {total} bytes"),
            })?;
        Ok(SharedPool {
            mem: Arc::new(PoolMemory {
                base,
                layout,
                slot_bytes,
                slots,
            }),
        })
    }

    pub fn slots(&self) -> u32 {
        self.mem.slots
    }

    pub fn slot_bytes(&self) -> usize {
        self.mem.slot_bytes
    }

    /// Address of the pool. It is 16 KiB-aligned and [`total_bytes`](Self::total_bytes) long.
    pub fn base(&self) -> NonNull<u8> {
        self.mem.base
    }

    /// Length of the allocation: the slots, rounded up to a whole number of 16 KiB pages.
    pub fn total_bytes(&self) -> usize {
        self.mem.layout.size()
    }

    /// Address of a slot.
    ///
    /// # Panics
    /// If `slot` is out of range.
    pub fn slot_ptr(&self, slot: u32) -> NonNull<u8> {
        assert!(
            slot < self.mem.slots,
            "slot {slot} of a pool with {} slots",
            self.mem.slots
        );
        // SAFETY: the offset is inside the allocation, which is at most `isize::MAX` bytes.
        unsafe { self.mem.base.add(slot as usize * self.mem.slot_bytes) }
    }

    /// Copies `len` bytes out of a slot, starting `offset` bytes into it.
    ///
    /// # Panics
    /// If the range does not lie inside the slot or `dst` is shorter than `len`.
    #[inline]
    pub fn read(&self, slot: u32, offset: usize, dst: &mut [u8]) {
        assert!(offset + dst.len() <= self.mem.slot_bytes);
        // SAFETY: the source range is inside the slot (checked above and by `slot_ptr`), `dst`
        // is a distinct allocation, and the protocol on the type excludes a concurrent writer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.slot_ptr(slot).as_ptr().add(offset),
                dst.as_mut_ptr(),
                dst.len(),
            );
        }
    }

    /// Copies `src` into a slot, starting `offset` bytes into it.
    ///
    /// # Panics
    /// If the range does not lie inside the slot.
    #[inline]
    pub fn write(&self, slot: u32, offset: usize, src: &[u8]) {
        assert!(offset + src.len() <= self.mem.slot_bytes);
        // SAFETY: the destination range is inside the slot, `src` is a distinct allocation, and
        // the protocol on the type excludes any other user of these bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.slot_ptr(slot).as_ptr().add(offset),
                src.len(),
            );
        }
    }

    /// The cache's view of this pool.
    pub fn store(&self) -> HostKvStore {
        HostKvStore { pool: self.clone() }
    }
}

/// Tier 0 over a [`SharedPool`]: what `engine_kv::KvCache` is given when the backend's KV
/// memory is host-visible (the CPU backend, and Metal's shared storage).
pub struct HostKvStore {
    pool: SharedPool,
}

impl HostKvStore {
    pub fn pool(&self) -> &SharedPool {
        &self.pool
    }
}

impl Tier0Store for HostKvStore {
    fn num_slots(&self) -> u32 {
        self.pool.slots()
    }

    fn slot_bytes(&self) -> usize {
        self.pool.slot_bytes()
    }

    fn upload(&mut self, slot: u32, src: &[u8]) -> Result<()> {
        check_len(src.len(), self.pool.slot_bytes())?;
        self.pool.write(slot, 0, src);
        Ok(())
    }

    fn download(&mut self, slot: u32, dst: &mut [u8]) -> Result<()> {
        check_len(dst.len(), self.pool.slot_bytes())?;
        self.pool.read(slot, 0, dst);
        Ok(())
    }

    fn copy(&mut self, src: u32, dst: u32) -> Result<()> {
        if src != dst {
            // SAFETY: two different slots of one pool do not overlap, both are in range
            // (`slot_ptr` checks), and the protocol on `SharedPool` excludes other users.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.pool.slot_ptr(src).as_ptr(),
                    self.pool.slot_ptr(dst).as_ptr(),
                    self.pool.slot_bytes(),
                );
            }
        }
        Ok(())
    }

    fn host_ptr(&self, slot: u32) -> Option<NonNull<u8>> {
        Some(self.pool.slot_ptr(slot))
    }
}

fn check_len(got: usize, slot_bytes: usize) -> Result<()> {
    if got == slot_bytes {
        Ok(())
    } else {
        Err(EngineError::Protocol(format!(
            "a KV block transfer of {got} bytes for slots of {slot_bytes} bytes"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> KvLayout {
        KvLayout {
            block_tokens: 16,
            layers: 3,
            kv_heads: 2,
            head_dim: 8,
            dtype: KvDtype::F16,
            index_layers: 0,
            index_dim: 0,
            index_pool: 0,
        }
    }

    #[test]
    fn indexer_regions_follow_the_keys_and_values_without_overlap() {
        for (dtype, block_tokens) in [(KvDtype::F16, 16), (KvDtype::F32, 32)] {
            let l = KvLayout {
                dtype,
                block_tokens,
                index_layers: 2,
                index_dim: 4,
                index_pool: 4,
                ..layout()
            };
            let groups = block_tokens as usize / 4;
            let mut seen = vec![0u8; l.block_bytes()];
            let mut mark = |off: usize, len: usize| {
                for b in &mut seen[off..off + len] {
                    *b += 1;
                }
            };
            for layer in 0..3 {
                for token in 0..block_tokens as usize {
                    mark(l.key_offset(layer, token), l.token_bytes());
                    mark(l.value_offset(layer, token), l.token_bytes());
                }
            }
            for layer in 0..2 {
                for token in 0..block_tokens as usize {
                    mark(l.index_raw_offset(layer, token), l.index_key_bytes());
                }
                for group in 0..groups {
                    mark(l.index_pool_offset(layer, group), l.index_key_bytes());
                }
            }
            assert!(seen.iter().all(|&n| n == 1));
            assert_eq!(
                l.block_bytes(),
                l.kv_bytes() + 2 * (block_tokens as usize + groups) * 4 * dtype.bytes()
            );
        }
        // A model without an indexer keeps today's block exactly.
        assert_eq!(layout().block_bytes(), layout().kv_bytes());
    }

    #[test]
    fn regions_tile_the_block_without_overlap() {
        for dtype in [KvDtype::F16, KvDtype::F32] {
            let l = KvLayout { dtype, ..layout() };
            let mut seen = vec![0u8; l.block_bytes()];
            for layer in 0..3 {
                for token in 0..16 {
                    for off in [l.key_offset(layer, token), l.value_offset(layer, token)] {
                        for b in &mut seen[off..off + l.token_bytes()] {
                            *b += 1;
                        }
                    }
                }
            }
            assert!(seen.iter().all(|&n| n == 1));
            assert_eq!(l.block_bytes(), 3 * 2 * 16 * 2 * 8 * dtype.bytes());
        }
        assert_ne!(KvDtype::F16.hash_tag(), KvDtype::F32.hash_tag());
    }

    #[test]
    fn pool_is_page_aligned_zeroed_and_shared_with_its_store() {
        let pool = SharedPool::new(5, 6000).unwrap();
        assert_eq!(pool.slot_bytes(), 8192);
        assert_eq!(pool.base().as_ptr() as usize % POOL_ALIGN, 0);
        assert_eq!(pool.total_bytes(), 49152); // 40960 rounded up to 16 KiB pages
        let mut buf = vec![1u8; 8192];
        pool.read(4, 0, &mut buf);
        assert!(buf.iter().all(|&b| b == 0));

        let mut store = pool.store();
        assert_eq!((store.num_slots(), store.slot_bytes()), (5, 8192));
        let block: Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
        store.upload(2, &block).unwrap();
        store.copy(2, 3).unwrap();
        store.copy(3, 3).unwrap();
        let mut back = vec![0u8; 8192];
        store.download(3, &mut back).unwrap();
        assert_eq!(back, block);
        // The backend's view sees what the store wrote.
        let mut part = [0u8; 4];
        pool.read(3, 100, &mut part);
        assert_eq!(part, block[100..104]);
        pool.write(3, 100, &[9, 9, 9, 9]);
        store.download(3, &mut back).unwrap();
        assert_eq!(&back[100..104], &[9, 9, 9, 9]);
        assert_eq!(store.host_ptr(1), Some(pool.slot_ptr(1)));
        assert_eq!(store.host_ptr(1).unwrap().as_ptr() as usize % 4096, 0);

        assert!(store.upload(0, &block[..100]).is_err());
        assert!(SharedPool::new(0, 6000).is_err());
        assert!(SharedPool::new(1, 0).is_err());
    }

    #[test]
    fn block_size_must_be_16_or_32() {
        let json = r#"{"model_type":"llama","vocab_size":32,"hidden_size":16,"intermediate_size":32,
            "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
            "max_position_embeddings":64}"#;
        let config = ModelConfig::from_hf_json(json).unwrap();
        let l = KvLayout::for_model(&config, 32, KvDtype::F32).unwrap();
        assert_eq!((l.layers, l.kv_heads, l.head_dim), (2, 2, 4));
        assert!(KvLayout::for_model(&config, 8, KvDtype::F16).is_err());
    }
}
