//! `KvCache`: sequences, prefix sharing and copy-on-write over the block slab.
//!
//! The control plane owns one `KvCache` and is its only caller. Tiering (eviction, demotion,
//! NVMe transfers, watermarks) is in `tiering.rs`; the accounting audit is in `audit.rs`.
//!
//! # A sequence's life
//!
//! 1. [`begin_sequence`](KvCache::begin_sequence) hashes the prompt block by block and pins the
//!    longest run of sealed blocks the cache already has. Blocks in a lower tier are brought
//!    back; [`status`](KvCache::status) says when the sequence can run.
//! 2. [`append`](KvCache::append) reserves KV slots for the tokens of the next batch.
//! 3. The backend computes them. [`commit`](KvCache::commit) then records that, and each block
//!    that became full is **sealed**: hashed and entered in the prefix index. If an equal block
//!    is already there the two are merged, which is how sequences that prefill the same prompt
//!    at the same time still end up sharing it.
//! 4. [`fork`](KvCache::fork) gives a second sequence the same blocks. The partly filled tail is
//!    shared until one of them appends, and is copied then (copy-on-write).
//! 5. [`rollback`](KvCache::rollback) takes back tokens that were appended but will not be
//!    committed: the rejected part of a speculative draft, or a batch that failed.
//! 6. [`release`](KvCache::release) unpins everything. Sealed blocks stay cached for later
//!    prefix matches; the unsealed tail is freed.
//!
//! # No allocation after construction
//!
//! Every table is sized in [`KvCache::new`]: the slab, the index, the eviction heaps, the free
//! lists, each sequence's block table. Nothing a per-token path calls can grow one
//! (invariant 1); `tests/zero_alloc.rs` counts allocations to prove it.

use crate::hash::HashDomain;
use crate::heap::EvictHeap;
use crate::index::PrefixIndex;
use crate::io::{IoCompletion, IoEngine, IoEngineKind, NvmeFile, open_engine};
use crate::meta::{BlockMeta, BlockState, flags};
use crate::pool::{HostPool, Tier0Store, slot_bytes_for};
use engine_core::config::KV_BLOCK_TOKENS;
use engine_core::{EngineError, Result, Watermarks};
use std::collections::VecDeque;
use std::path::PathBuf;

/// "No slot": in a block table, a block that is not in tier 0 yet.
pub const NO_SLOT: u32 = u32::MAX;

pub(crate) const T0: u8 = 0;
pub(crate) const T1: u8 = 1;
pub(crate) const T2: u8 = 2;

#[derive(Debug, Clone)]
pub struct KvConfig {
    /// Tokens per block: 16 or 32.
    pub block_tokens: u32,
    /// Bytes of KV data in one block, for all layers. Every slot is this rounded up to 4 KiB.
    pub block_bytes: usize,
    /// Slots of pinned host RAM between tier 0 and NVMe. 0 on unified memory, where tier 0 is
    /// host memory already.
    pub tier1_slots: u32,
    /// Lock tier 1 into RAM. Failing to lock it is an error.
    pub pin_tier1: bool,
    /// The NVMe tier, if any. Without it the last RAM tier's evictions are dropped.
    pub nvme: Option<NvmeConfig>,
    pub max_sequences: u32,
    /// Longest sequence, in blocks (at most 65535: `BlockMeta::tree_depth` is 16 bits).
    pub max_blocks_per_seq: u32,
    /// Most tokens a sequence may have appended but not yet sealed into blocks: the largest
    /// prefill chunk plus one block.
    pub max_unsealed_tokens: u32,
    pub watermarks: Watermarks,
}

#[derive(Debug, Clone)]
pub struct NvmeConfig {
    /// Where `kv_cache.bin` goes. Scratch: emptied when opened, deleted when the cache is
    /// dropped.
    pub path: PathBuf,
    pub slots: u32,
    /// Bypass the page cache (`O_DIRECT` / `F_NOCACHE`). Turning it off is logged as a warning.
    pub direct_io: bool,
    pub engine: IoEngineKind,
    /// Transfers that may be in flight at once.
    pub io_depth: u32,
    /// Size of the thread pool, when that engine is used.
    pub io_threads: u32,
}

/// A handle to a sequence. Stale handles (used after `release`) are detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SeqId {
    index: u32,
    generation: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqStatus {
    /// Every block is in tier 0 and the block table is complete.
    Ready,
    /// Some blocks are still being read back from NVMe.
    Restoring,
    /// A block could not be read back. The sequence must be released and started again.
    Failed,
}

/// Counters since the cache was created.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvStats {
    /// Blocks a new sequence found already cached.
    pub prefix_hit_blocks: u64,
    /// Blocks merged with an equal block when they were sealed.
    pub dedup_at_seal: u64,
    /// Sealed blocks kept private because their twin was in transit.
    pub private_seals: u64,
    pub blocks_sealed: u64,
    pub cow_copies: u64,
    /// Tokens taken back by [`KvCache::rollback`].
    pub rolled_back: u64,
    pub moved_to_tier1: u64,
    pub promoted_from_tier1: u64,
    /// Blocks written to NVMe (writes completed).
    pub spilled: u64,
    /// Blocks read back from NVMe (reads completed).
    pub restored: u64,
    /// RAM copies dropped without a write because the block was already on NVMe.
    pub instant_drops: u64,
    /// Cached blocks deleted outright.
    pub dropped: u64,
    pub io_errors: u64,
}

/// Occupancy right now.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvUsage {
    pub tier0_slots: u32,
    pub tier0_used: u32,
    pub tier1_slots: u32,
    pub tier1_used: u32,
    pub nvme_slots: u32,
    pub nvme_used: u32,
    /// Blocks that exist (records in use).
    pub blocks: u32,
    /// Cached (unpinned, evictable) blocks per tier.
    pub cached: [u32; 3],
    pub sequences: u32,
    /// NVMe transfers in flight or queued.
    pub io_pending: u32,
}

pub(crate) struct Sequence {
    pub live: bool,
    pub generation: u32,
    /// Slab ids, one per block. The first `sealed` are sealed.
    pub blocks: Vec<u32>,
    /// `SequenceBlockTable.gpu_slot_table`: the tier-0 slot of each block, or `NO_SLOT`.
    pub table: Vec<u32>,
    /// Blocks before this index are known to be in tier 0 with their table entry filled.
    pub ready_cursor: u32,
    /// Tokens that have a slot.
    pub appended: u64,
    /// Tokens whose KV data has been computed.
    pub committed: u64,
    pub sealed: u32,
    /// Hash of the last sealed block (the root hash if none).
    pub chain: u128,
    /// The tokens after the last sealed block.
    pub unsealed: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum OpKind {
    /// A block is being written to NVMe from the RAM slot named here.
    Write { src_tier: u8, src_slot: u32 },
    /// A block is being read back, into a staging buffer (or straight into its tier-0 slot when
    /// `staging` is `NO_SLOT`).
    Read { staging: u32 },
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Op {
    pub block: u32,
    pub kind: OpKind,
}

pub(crate) struct Nvme {
    // Declared first, so dropped first: the engine must have stopped before the staging pool
    // and the file go away.
    pub engine: Box<dyn IoEngine>,
    pub file: NvmeFile,
    /// Bounce buffers for reads when tier 0 is device memory.
    pub staging: HostPool,
    pub free_staging: Vec<u32>,
    pub free_slots: Vec<u32>,
    pub ops: Box<[Option<Op>]>,
    pub free_ops: Vec<u32>,
    /// Blocks waiting for a read to be submitted.
    pub pending_restores: VecDeque<u32>,
    pub completions: Vec<IoCompletion>,
    /// Where the next search for a mirror to give up starts.
    pub unmirror_cursor: u32,
}

pub struct KvCache<T: Tier0Store> {
    // Declared first, so dropped first: no transfer may outlive the pools it points into.
    pub(crate) nvme: Option<Nvme>,
    pub(crate) tier0: T,
    pub(crate) tier1: HostPool,
    pub(crate) cfg: KvConfig,
    pub(crate) block_tokens: u32,
    pub(crate) slot_bytes: usize,
    pub(crate) domain: HashDomain,
    pub(crate) root: u128,
    pub(crate) metas: Box<[BlockMeta]>,
    pub(crate) free_metas: Vec<u32>,
    /// Per block: the tier-0 slot held for it while it is being read back.
    pub(crate) reserved_t0: Box<[u32]>,
    pub(crate) index: PrefixIndex,
    pub(crate) heaps: [EvictHeap; 3],
    pub(crate) free_t0: Vec<u32>,
    pub(crate) free_t1: Vec<u32>,
    /// Writes in flight per RAM tier: slots that are about to become free.
    pub(crate) evicting: [u32; 2],
    /// Blocks in RAM that also have a valid copy on NVMe.
    pub(crate) mirrored_resident: u32,
    pub(crate) seqs: Box<[Sequence]>,
    pub(crate) free_seqs: Vec<u32>,
    pub(crate) scratch: Vec<u32>,
    pub(crate) tick: u64,
    pub(crate) stats: KvStats,
}

pub(crate) fn internal(what: &str) -> EngineError {
    EngineError::Backend {
        backend: "KV cache",
        reason: format!("internal accounting error: {what}"),
    }
}

/// A free list that hands out `0, 1, 2, ...` first.
fn free_list(count: u32) -> Vec<u32> {
    (0..count).rev().collect()
}

impl<T: Tier0Store> KvCache<T> {
    /// Builds a cache over `tier0`. `domain` says which model, KV dtype, adapter and tenant the
    /// blocks belong to.
    pub fn new(cfg: KvConfig, domain: HashDomain, tier0: T) -> Result<Self> {
        Self::with_engine_wrapper(cfg, domain, tier0, |engine| engine)
    }

    /// As [`new`](Self::new), passing the NVMe tier's I/O engine through `wrap` first. Tests use
    /// it to inject I/O failures.
    pub fn with_engine_wrapper(
        cfg: KvConfig,
        domain: HashDomain,
        tier0: T,
        wrap: impl FnOnce(Box<dyn IoEngine>) -> Box<dyn IoEngine>,
    ) -> Result<Self> {
        let config = |reason: String| EngineError::Config(reason);
        if !KV_BLOCK_TOKENS.contains(&cfg.block_tokens) {
            return Err(config(format!(
                "block_tokens must be 16 or 32, got {}",
                cfg.block_tokens
            )));
        }
        cfg.watermarks.validate()?;
        let slot_bytes = slot_bytes_for(cfg.block_bytes)?;
        if tier0.slot_bytes() != slot_bytes {
            return Err(config(format!(
                "tier 0 has slots of {} bytes, blocks of {} bytes need {slot_bytes}",
                tier0.slot_bytes(),
                cfg.block_bytes
            )));
        }
        let t0_slots = tier0.num_slots();
        if t0_slots == 0 || u64::from(t0_slots) * u64::from(cfg.block_tokens) > u64::from(NO_SLOT) {
            return Err(config(format!(
                "tier 0 must have between 1 and {} slots, got {t0_slots}",
                NO_SLOT / cfg.block_tokens
            )));
        }
        if cfg.max_sequences == 0
            || cfg.max_blocks_per_seq == 0
            || cfg.max_blocks_per_seq > u32::from(u16::MAX)
        {
            return Err(config(format!(
                "max_sequences must be at least 1 and max_blocks_per_seq between 1 and 65535, got \
                 {} and {}",
                cfg.max_sequences, cfg.max_blocks_per_seq
            )));
        }
        if cfg.max_unsealed_tokens < cfg.block_tokens {
            return Err(config(format!(
                "max_unsealed_tokens ({}) must be at least one block ({})",
                cfg.max_unsealed_tokens, cfg.block_tokens
            )));
        }
        let host_visible = tier0.host_ptr(0).is_some();
        let nvme_slots = cfg.nvme.as_ref().map_or(0, |n| n.slots);
        if cfg.nvme.is_some() && cfg.tier1_slots == 0 && !host_visible {
            return Err(config(
                "tier 0 is device memory, so the NVMe tier needs a host tier in between \
                 (tier1_slots > 0)"
                    .to_owned(),
            ));
        }
        let total = u64::from(t0_slots) + u64::from(cfg.tier1_slots) + u64::from(nvme_slots);
        if total >= u64::from(NO_SLOT) {
            return Err(config(format!("{total} blocks in all tiers is too many")));
        }
        let total = total as usize;

        let tier1 = HostPool::new(cfg.tier1_slots, cfg.block_bytes, cfg.pin_tier1)?;
        let nvme = match &cfg.nvme {
            None => None,
            Some(n) => {
                let file = NvmeFile::create(&n.path, n.slots, slot_bytes, n.direct_io)?;
                let engine = wrap(open_engine(n.engine, &file, n.io_depth, n.io_threads)?);
                let depth = engine.capacity() as u32;
                let staging_slots = if host_visible { 0 } else { depth };
                Some(Nvme {
                    engine,
                    staging: HostPool::new(staging_slots, cfg.block_bytes, false)?,
                    free_staging: free_list(staging_slots),
                    free_slots: free_list(n.slots),
                    ops: (0..depth).map(|_| None).collect(),
                    free_ops: free_list(depth),
                    pending_restores: VecDeque::with_capacity(total),
                    completions: Vec::with_capacity(depth as usize),
                    unmirror_cursor: 0,
                    file,
                })
            }
        };

        let seqs = (0..cfg.max_sequences)
            .map(|_| Sequence {
                live: false,
                generation: 0,
                blocks: Vec::with_capacity(cfg.max_blocks_per_seq as usize),
                table: Vec::with_capacity(cfg.max_blocks_per_seq as usize),
                ready_cursor: 0,
                appended: 0,
                committed: 0,
                sealed: 0,
                chain: 0,
                unsealed: Vec::with_capacity(cfg.max_unsealed_tokens as usize),
            })
            .collect();

        Ok(KvCache {
            nvme,
            tier1,
            block_tokens: cfg.block_tokens,
            slot_bytes,
            root: domain.root(cfg.block_tokens),
            domain,
            metas: (0..total).map(|_| BlockMeta::default()).collect(),
            free_metas: free_list(total as u32),
            reserved_t0: vec![NO_SLOT; total].into_boxed_slice(),
            index: PrefixIndex::new(total),
            heaps: [
                EvictHeap::new(total, t0_slots as usize),
                EvictHeap::new(total, cfg.tier1_slots as usize),
                EvictHeap::new(total, nvme_slots as usize),
            ],
            free_t0: free_list(t0_slots),
            free_t1: free_list(cfg.tier1_slots),
            evicting: [0; 2],
            mirrored_resident: 0,
            seqs,
            free_seqs: free_list(cfg.max_sequences),
            // The most slots one `append` can need: a block per token boundary, plus a copy.
            scratch: Vec::with_capacity((cfg.max_unsealed_tokens / cfg.block_tokens) as usize + 2),
            tick: 0,
            stats: KvStats::default(),
            tier0,
            cfg,
        })
    }

    // ----- accessors ---------------------------------------------------------------------

    pub fn config(&self) -> &KvConfig {
        &self.cfg
    }

    pub fn block_tokens(&self) -> u32 {
        self.block_tokens
    }

    /// Bytes per slot in every tier: the block size rounded up to 4 KiB.
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn tier0(&self) -> &T {
        &self.tier0
    }

    /// Tier 0, for whatever writes KV data into the slots [`append`](Self::append) hands out.
    pub fn tier0_mut(&mut self) -> &mut T {
        &mut self.tier0
    }

    pub fn stats(&self) -> KvStats {
        self.stats
    }

    /// The scheduler's clock. Blocks are stamped with it when pinned and when released; it
    /// breaks ties between cached blocks of equal depth.
    pub fn advance_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// The record of a block, by slab id (ids come from [`blocks`](Self::blocks)).
    pub fn block_meta(&self, id: u32) -> &BlockMeta {
        &self.metas[id as usize]
    }

    /// The path of `kv_cache.bin`, if there is an NVMe tier.
    pub fn nvme_path(&self) -> Option<&std::path::Path> {
        self.nvme.as_ref().map(|n| n.file.path())
    }

    /// The name of the NVMe tier's I/O engine, if there is one.
    pub fn io_engine_name(&self) -> Option<&'static str> {
        self.nvme.as_ref().map(|n| n.engine.name())
    }

    pub fn usage(&self) -> KvUsage {
        let (nvme_slots, nvme_free, io_pending) = self.nvme.as_ref().map_or((0, 0, 0), |n| {
            (
                n.file.slots(),
                n.free_slots.len() as u32,
                (n.engine.in_flight() + n.pending_restores.len()) as u32,
            )
        });
        KvUsage {
            tier0_slots: self.tier0.num_slots(),
            tier0_used: self.used(T0),
            tier1_slots: self.tier1.slots(),
            tier1_used: self.used(T1),
            nvme_slots,
            nvme_used: nvme_slots - nvme_free,
            blocks: (self.metas.len() - self.free_metas.len()) as u32,
            cached: [
                self.heaps[0].len() as u32,
                self.heaps[1].len() as u32,
                self.heaps[2].len() as u32,
            ],
            sequences: self.cfg.max_sequences - self.free_seqs.len() as u32,
            io_pending,
        }
    }

    pub(crate) fn used(&self, tier: u8) -> u32 {
        match tier {
            T0 => self.tier0.num_slots() - self.free_t0.len() as u32,
            _ => self.tier1.slots() - self.free_t1.len() as u32,
        }
    }

    fn seq_index(&self, seq: SeqId) -> Result<usize> {
        match self.seqs.get(seq.index as usize) {
            Some(s) if s.live && s.generation == seq.generation => Ok(seq.index as usize),
            _ => Err(EngineError::Protocol(format!(
                "sequence handle {}/{} is stale or unknown",
                seq.index, seq.generation
            ))),
        }
    }

    /// Tokens the sequence holds slots for.
    pub fn len(&self, seq: SeqId) -> Result<u64> {
        Ok(self.seqs[self.seq_index(seq)?].appended)
    }

    /// Tokens whose KV data has been committed.
    pub fn committed_len(&self, seq: SeqId) -> Result<u64> {
        Ok(self.seqs[self.seq_index(seq)?].committed)
    }

    /// The sequence's blocks as slab ids, in order.
    pub fn blocks(&self, seq: SeqId) -> Result<&[u32]> {
        Ok(&self.seqs[self.seq_index(seq)?].blocks)
    }

    /// The sequence's `gpu_slot_table`: the tier-0 slot of each block. Complete once
    /// [`status`](Self::status) has returned [`SeqStatus::Ready`]; before that, blocks still on
    /// their way are [`NO_SLOT`].
    pub fn block_table(&self, seq: SeqId) -> Result<&[u32]> {
        Ok(&self.seqs[self.seq_index(seq)?].table)
    }

    /// Whether the sequence can run, filling in the block table for blocks that have arrived.
    pub fn status(&mut self, seq: SeqId) -> Result<SeqStatus> {
        let s = self.seq_index(seq)?;
        let seq = &mut self.seqs[s];
        while (seq.ready_cursor as usize) < seq.blocks.len() {
            let at = seq.ready_cursor as usize;
            let meta = &self.metas[seq.blocks[at] as usize];
            if meta.has(flags::FAILED) {
                return Ok(SeqStatus::Failed);
            }
            if meta.tier_id() != T0 {
                return Ok(SeqStatus::Restoring);
            }
            seq.table[at] = meta.physical_slot;
            seq.ready_cursor += 1;
        }
        Ok(SeqStatus::Ready)
    }

    // ----- block records -----------------------------------------------------------------

    pub(crate) fn alloc_meta(&mut self) -> Result<u32> {
        // There are as many records as slots in all tiers and every block owns a slot, so a
        // caller that holds a slot always finds a record.
        self.free_metas
            .pop()
            .ok_or_else(|| internal("no free block record although a slot was free"))
    }

    pub(crate) fn free_meta(&mut self, id: u32) {
        self.metas[id as usize] = BlockMeta::default();
        self.reserved_t0[id as usize] = NO_SLOT;
        self.free_metas.push(id);
    }

    /// Starts a new unsealed block in tier-0 slot `slot`, pinned once.
    fn new_tail_block(&mut self, slot: u32, depth: u16) -> Result<u32> {
        let id = self.alloc_meta()?;
        let meta = &mut self.metas[id as usize];
        meta.physical_slot = slot;
        meta.tree_depth = depth;
        meta.set_tier(T0);
        meta.set_state(BlockState::Active);
        meta.set_refs(1);
        meta.set_flag(flags::DIRTY);
        meta.set_tick(self.tick);
        Ok(id)
    }

    /// Adds one pin to an indexed block, bringing it towards tier 0 if it is elsewhere.
    /// `Ok(false)` means tier 0 has no room for it right now and nothing was changed.
    pub(crate) fn pin_indexed(&mut self, id: u32) -> Result<bool> {
        let meta = &self.metas[id as usize];
        let (tier, state, slot) = (meta.tier_id(), meta.state(), meta.physical_slot);
        let (depth, tick) = (meta.tree_depth, meta.tick());
        match (tier, state) {
            (T0, BlockState::Active | BlockState::Evicting) => {}
            (T0, BlockState::Cached) => {
                self.heaps[0].remove(id);
                self.metas[id as usize].set_state(BlockState::Active);
            }
            (T1, BlockState::Cached | BlockState::Evicting) => {
                // Out of the heap first: making room in tier 0 may evict from tier 1, and it
                // must not pick this block.
                let cached = state == BlockState::Cached;
                if cached {
                    self.heaps[1].remove(id);
                }
                let room = self.take_t0_slot().and_then(|room| match room {
                    Some(t0) => match self.tier0.upload(t0, self.tier1.slot(slot)) {
                        Ok(()) => Ok(Some(t0)),
                        Err(e) => {
                            self.free_t0.push(t0);
                            Err(e)
                        }
                    },
                    None => Ok(None),
                });
                let t0 = match room {
                    Ok(Some(t0)) => t0,
                    other => {
                        if cached {
                            self.heaps[1].push(id, depth, tick);
                        }
                        return other.map(|_| false);
                    }
                };
                let meta = &mut self.metas[id as usize];
                meta.physical_slot = t0;
                meta.set_tier(T0);
                if cached {
                    meta.set_state(BlockState::Active);
                    self.free_t1.push(slot);
                }
                // If it is being written out, the write still reads the tier-1 slot; the slot
                // is freed when the write completes.
                self.stats.promoted_from_tier1 += 1;
            }
            (T2, BlockState::Cached) => {
                self.heaps[2].remove(id);
                let t0 = match self.take_t0_slot() {
                    Ok(Some(t0)) => t0,
                    other => {
                        self.heaps[2].push(id, depth, tick);
                        return other.map(|_| false);
                    }
                };
                self.reserved_t0[id as usize] = t0;
                self.metas[id as usize].set_state(BlockState::Prefetching);
                let nvme = self
                    .nvme
                    .as_mut()
                    .ok_or_else(|| internal("tier 2 without NVMe"))?;
                nvme.pending_restores.push_back(id);
            }
            (T2, BlockState::Prefetching) => {}
            _ => return Err(internal("an indexed block is in an impossible state")),
        }
        let meta = &self.metas[id as usize];
        meta.set_refs(meta.refs() + 1);
        meta.set_tick(self.tick);
        Ok(true)
    }

    /// Removes one pin. A block nobody pins any more becomes cached if it can be found again
    /// through the index, and is freed otherwise.
    fn unpin(&mut self, id: u32) {
        let meta = &self.metas[id as usize];
        let refs = meta.refs() - 1;
        meta.set_refs(refs);
        if refs > 0 || meta.state() != BlockState::Active {
            // Still pinned, or a transfer is in flight and its completion settles the block.
            return;
        }
        if !meta.is_sealed() || meta.has(flags::UNINDEXED) {
            self.free_private(id);
        } else {
            meta.set_state(BlockState::Cached);
            meta.set_tick(self.tick);
            let (tier, depth) = (meta.tier_id(), meta.tree_depth);
            self.heaps[tier as usize].push(id, depth, self.tick);
        }
    }

    /// Frees a block that is not in the index: an unsealed tail, a private duplicate, or a
    /// block whose restore failed.
    pub(crate) fn free_private(&mut self, id: u32) {
        let meta = &self.metas[id as usize];
        let (tier, slot, lba) = (meta.tier_id(), meta.physical_slot, meta.nvme_lba);
        let mirrored = meta.has(flags::MIRRORED_ON_NVME);
        match tier {
            T0 => self.free_t0.push(slot),
            T1 => self.free_t1.push(slot),
            _ => {}
        }
        if tier == T2 || mirrored {
            if let Some(nvme) = self.nvme.as_mut() {
                nvme.free_slots.push(nvme.file.slot_at(lba));
            }
            if tier != T2 {
                self.mirrored_resident -= 1;
            }
        }
        self.free_meta(id);
    }

    // ----- sequences ---------------------------------------------------------------------

    /// Starts a sequence for `prompt`, reusing the longest cached prefix of it.
    ///
    /// Returns the handle and the number of prompt tokens already covered by cached blocks (a
    /// multiple of the block size). At least one token is always left to compute, because the
    /// backend must run the prompt's last token to produce the first output. The rest of the
    /// prompt is fed through [`append`](Self::append) and [`commit`](Self::commit).
    ///
    /// The match also stops early if tier 0 has no room to bring a cached block back.
    pub fn begin_sequence(&mut self, prompt: &[u32]) -> Result<(SeqId, usize)> {
        let Some(s) = self.free_seqs.pop() else {
            return Err(EngineError::KvExhausted {
                tier: "sequence table",
                needed: 1,
                free: 0,
            });
        };
        let b = self.block_tokens as usize;
        {
            let seq = &mut self.seqs[s as usize];
            seq.live = true;
            seq.ready_cursor = 0;
            seq.sealed = 0;
            seq.chain = self.root;
        }
        let max_blocks =
            (prompt.len().saturating_sub(1) / b).min(self.cfg.max_blocks_per_seq as usize);
        let mut matched = 0usize;
        let mut failure = None;
        for i in 0..max_blocks {
            let parent = self.seqs[s as usize].chain;
            let hash = self.domain.chain(parent, &prompt[i * b..(i + 1) * b]);
            let Some(id) = self.index.get(hash, &self.metas) else {
                break;
            };
            let meta = &self.metas[id as usize];
            if meta.parent_hash != parent || meta.tree_depth as usize != i + 1 {
                break; // the same hash from a different chain: not this prefix
            }
            match self.pin_indexed(id) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            }
            let meta = &self.metas[id as usize];
            let slot = if meta.tier_id() == T0 {
                meta.physical_slot
            } else {
                NO_SLOT
            };
            let seq = &mut self.seqs[s as usize];
            seq.blocks.push(id);
            seq.table.push(slot);
            seq.chain = hash;
            seq.sealed += 1;
            matched += 1;
        }
        {
            let seq = &mut self.seqs[s as usize];
            seq.appended = (matched * b) as u64;
            seq.committed = seq.appended;
        }
        let failure = failure.or_else(|| self.pump_restores().err());
        if let Some(e) = failure {
            self.release_index(s as usize);
            return Err(e);
        }
        self.stats.prefix_hit_blocks += matched as u64;
        let generation = self.seqs[s as usize].generation;
        Ok((
            SeqId {
                index: s,
                generation,
            },
            matched * b,
        ))
    }

    /// Reserves KV slots for `tokens`, the next tokens of the sequence, and writes each token's
    /// slot to `slots` (`block slot * block size + offset`, what `ExecutionBatch::slot_mapping`
    /// holds). The backend then computes the tokens and the caller calls
    /// [`commit`](Self::commit).
    ///
    /// All or nothing: if tier 0 cannot supply every block needed at once, the sequence is left
    /// as it was and [`EngineError::KvExhausted`] is returned (cached blocks may have been
    /// evicted in the attempt). The caller then lets I/O finish ([`poll_io`](Self::poll_io),
    /// [`maintain`](Self::maintain)) or preempts a sequence, and retries.
    pub fn append(&mut self, seq: SeqId, tokens: &[u32], slots: &mut [u32]) -> Result<()> {
        let s = self.seq_index(seq)?;
        let n = tokens.len();
        if slots.len() != n {
            return Err(EngineError::Protocol(format!(
                "append of {n} tokens was given room for {} slots",
                slots.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let b = u64::from(self.block_tokens);
        let seq = &self.seqs[s];
        if seq.unsealed.len() + n > self.cfg.max_unsealed_tokens as usize {
            return Err(EngineError::Protocol(format!(
                "append of {n} tokens would leave {} unsealed, the limit is {}; commit first",
                seq.unsealed.len() + n,
                self.cfg.max_unsealed_tokens
            )));
        }
        let have = seq.blocks.len();
        let blocks_after = (seq.appended + n as u64).div_ceil(b) as usize;
        if blocks_after > self.cfg.max_blocks_per_seq as usize {
            return Err(EngineError::KvExhausted {
                tier: "sequence block table",
                needed: (blocks_after - have) as u32,
                free: self.cfg.max_blocks_per_seq - have as u32,
            });
        }
        let new_blocks = blocks_after - have;
        // A partly filled tail that a fork still shares is copied before it is written.
        let shared_tail = if seq.appended % b != 0 {
            let tail = seq.blocks[have - 1];
            (self.metas[tail as usize].refs() > 1).then_some(tail)
        } else {
            None
        };

        // Get every slot first, so that a shortage changes nothing.
        let needed = new_blocks + usize::from(shared_tail.is_some());
        self.scratch.clear();
        for _ in 0..needed {
            match self.take_t0_slot() {
                Ok(Some(slot)) => self.scratch.push(slot),
                other => {
                    let got = self.scratch.len() as u32;
                    self.free_t0.append(&mut self.scratch);
                    other?;
                    return Err(EngineError::KvExhausted {
                        tier: "tier 0",
                        needed: needed as u32,
                        free: got,
                    });
                }
            }
        }

        if let Some(old) = shared_tail {
            let slot = self
                .scratch
                .pop()
                .expect("a slot was reserved for the copy");
            let old_slot = self.metas[old as usize].physical_slot;
            if let Err(e) = self.tier0.copy(old_slot, slot) {
                self.free_t0.push(slot);
                self.free_t0.append(&mut self.scratch);
                return Err(e);
            }
            let copy = self.new_tail_block(slot, have as u16)?;
            let old_meta = &self.metas[old as usize];
            old_meta.set_refs(old_meta.refs() - 1);
            let seq = &mut self.seqs[s];
            seq.blocks[have - 1] = copy;
            seq.table[have - 1] = slot;
            self.stats.cow_copies += 1;
        }
        for i in have..blocks_after {
            let slot = self.scratch.pop().expect("a slot was reserved per block");
            let id = self.new_tail_block(slot, (i + 1) as u16)?;
            let seq = &mut self.seqs[s];
            seq.blocks.push(id);
            seq.table.push(slot);
        }

        let seq = &mut self.seqs[s];
        for (i, out) in slots.iter_mut().enumerate() {
            let position = seq.appended + i as u64;
            let block_slot = seq.table[(position / b) as usize];
            *out = block_slot * self.block_tokens + (position % b) as u32;
        }
        seq.unsealed.extend_from_slice(tokens);
        seq.appended += n as u64;
        Ok(())
    }

    /// Records that the KV data of the next `n` appended tokens has been computed. Every block
    /// this completes is sealed: hashed, and shared through the prefix index from then on.
    pub fn commit(&mut self, seq: SeqId, n: usize) -> Result<()> {
        let s = self.seq_index(seq)?;
        let b = u64::from(self.block_tokens);
        let seq = &mut self.seqs[s];
        if seq.committed + n as u64 > seq.appended {
            return Err(EngineError::Protocol(format!(
                "commit of {n} tokens, but only {} are appended and uncommitted",
                seq.appended - seq.committed
            )));
        }
        seq.committed += n as u64;
        while self.seqs[s].committed >= (u64::from(self.seqs[s].sealed) + 1) * b {
            self.seal_next(s)?;
        }
        Ok(())
    }

    /// Seals the first unsealed block of sequence `s`, which is full and computed.
    fn seal_next(&mut self, s: usize) -> Result<()> {
        let b = self.block_tokens as usize;
        let seq = &self.seqs[s];
        let at = seq.sealed as usize;
        let id = seq.blocks[at];
        let parent = seq.chain;
        let hash = self.domain.chain(parent, &seq.unsealed[..b]);
        let depth = (at + 1) as u16;
        debug_assert_eq!(
            self.metas[id as usize].refs(),
            1,
            "a tail is written by one owner"
        );

        let twin = self.index.get(hash, &self.metas).filter(|&e| {
            let twin = &self.metas[e as usize];
            twin.parent_hash == parent && twin.tree_depth == depth
        });
        let mut slot = self.metas[id as usize].physical_slot;
        let mut kept = id;
        match twin {
            None if self.index.get(hash, &self.metas).is_none() => {
                // The usual case: the first block with this prefix.
                let meta = &mut self.metas[id as usize];
                meta.hash = hash;
                meta.parent_hash = parent;
                self.index.insert(id, &self.metas);
            }
            Some(e) if self.metas[e as usize].tier_id() == T0 => {
                // An equal block is already in tier 0: use it and free ours.
                self.pin_indexed(e)?;
                self.free_t0.push(slot);
                self.free_meta(id);
                kept = e;
                slot = self.metas[e as usize].physical_slot;
                self.stats.dedup_at_seal += 1;
            }
            Some(e) if self.metas[e as usize].state() == BlockState::Cached => {
                // An equal block is cached in a lower tier, unpinned. Our copy is the same data
                // and is already in tier 0, so the cached block takes our slot and gives up its
                // place in RAM; a copy on NVMe stays as its mirror.
                let twin = &self.metas[e as usize];
                let (tier, old_slot) = (twin.tier_id(), twin.physical_slot);
                self.heaps[tier as usize].remove(e);
                if tier == T1 {
                    self.free_t1.push(old_slot);
                } else {
                    self.mirrored_resident += 1;
                }
                let twin = &mut self.metas[e as usize];
                twin.physical_slot = slot;
                twin.set_tier(T0);
                twin.set_state(BlockState::Active);
                twin.set_refs(1);
                twin.set_tick(self.tick);
                self.free_meta(id);
                kept = e;
                self.stats.dedup_at_seal += 1;
            }
            _ => {
                // The equal block is on its way to or from NVMe for another sequence (or, in
                // theory, a different chain produced the same hash). Keep ours to ourselves.
                let meta = &mut self.metas[id as usize];
                meta.hash = hash;
                meta.parent_hash = parent;
                meta.set_flag(flags::UNINDEXED);
                self.stats.private_seals += 1;
            }
        }
        let seq = &mut self.seqs[s];
        seq.blocks[at] = kept;
        seq.table[at] = slot;
        seq.chain = hash;
        seq.sealed += 1;
        seq.unsealed.drain(..b);
        self.stats.blocks_sealed += 1;
        Ok(())
    }

    /// Takes back every token that was appended but not committed, and frees the blocks that
    /// held only such tokens. Returns how many tokens were taken back.
    ///
    /// This is how a speculative draft is undone: the tokens the model confirmed are committed,
    /// then the rest is rolled back. A batch that failed is undone the same way. Whatever a
    /// backend wrote for the tokens taken back lies beyond the sequence's length, is never
    /// read, and is overwritten when those positions are appended again.
    pub fn rollback(&mut self, seq: SeqId) -> Result<usize> {
        let s = self.seq_index(seq)?;
        let b = u64::from(self.block_tokens);
        let seq = &self.seqs[s];
        let dropped = (seq.appended - seq.committed) as usize;
        if dropped == 0 {
            return Ok(0);
        }
        let keep = seq.committed.div_ceil(b) as usize;
        // A block past the committed length was made by this sequence's `append` and nothing
        // could share it since: a fork needs everything committed, and only full, committed
        // blocks are sealed.
        for &id in &seq.blocks[keep..] {
            let meta = &self.metas[id as usize];
            if meta.refs() != 1 || meta.is_sealed() || meta.state() != BlockState::Active {
                return Err(internal(
                    "a block of uncommitted tokens is shared or sealed",
                ));
            }
        }
        for i in (keep..self.seqs[s].blocks.len()).rev() {
            let id = self.seqs[s].blocks[i];
            self.unpin(id);
        }
        let seq = &mut self.seqs[s];
        seq.blocks.truncate(keep);
        seq.table.truncate(keep);
        seq.ready_cursor = seq.ready_cursor.min(keep as u32);
        let unsealed = seq.unsealed.len() - dropped;
        seq.unsealed.truncate(unsealed);
        seq.appended = seq.committed;
        self.stats.rolled_back += dropped as u64;
        Ok(dropped)
    }

    /// A second sequence with the same contents. Sealed blocks are shared for good; the partly
    /// filled tail is shared until either sequence appends, which copies it first.
    ///
    /// Every appended token must have been committed.
    pub fn fork(&mut self, seq: SeqId) -> Result<SeqId> {
        let s = self.seq_index(seq)?;
        if self.seqs[s].committed != self.seqs[s].appended {
            return Err(EngineError::Protocol(format!(
                "fork with {} appended tokens not yet committed",
                self.seqs[s].appended - self.seqs[s].committed
            )));
        }
        let Some(c) = self.free_seqs.pop() else {
            return Err(EngineError::KvExhausted {
                tier: "sequence table",
                needed: 1,
                free: 0,
            });
        };
        let c = c as usize;
        if c == s {
            return Err(internal("a free sequence slot is the live one"));
        }
        let (low, high) = self.seqs.split_at_mut(s.max(c));
        let (parent, child) = if s < c {
            (&low[s], &mut high[0])
        } else {
            (&high[0], &mut low[c])
        };
        child.live = true;
        child.blocks.extend_from_slice(&parent.blocks);
        child.table.extend_from_slice(&parent.table);
        child.unsealed.extend_from_slice(&parent.unsealed);
        child.ready_cursor = parent.ready_cursor;
        child.appended = parent.appended;
        child.committed = parent.committed;
        child.sealed = parent.sealed;
        child.chain = parent.chain;
        for &id in &child.blocks {
            let meta = &self.metas[id as usize];
            meta.set_refs(meta.refs() + 1);
            meta.set_tick(self.tick);
        }
        Ok(SeqId {
            index: c as u32,
            generation: child.generation,
        })
    }

    /// Ends a sequence. Its sealed blocks stay cached; everything else it held is freed. This is
    /// also how a sequence is preempted: release it, and begin it again later.
    pub fn release(&mut self, seq: SeqId) -> Result<()> {
        let s = self.seq_index(seq)?;
        self.release_index(s);
        Ok(())
    }

    fn release_index(&mut self, s: usize) {
        // Deepest first, so that the eviction heap sees a chain from its end.
        for i in (0..self.seqs[s].blocks.len()).rev() {
            let id = self.seqs[s].blocks[i];
            self.unpin(id);
        }
        let seq = &mut self.seqs[s];
        seq.live = false;
        seq.generation = seq.generation.wrapping_add(1);
        seq.blocks.clear();
        seq.table.clear();
        seq.unsealed.clear();
        seq.ready_cursor = 0;
        seq.appended = 0;
        seq.committed = 0;
        seq.sealed = 0;
        seq.chain = 0;
        self.free_seqs.push(s as u32);
    }
}

impl<T: Tier0Store> Drop for KvCache<T> {
    fn drop(&mut self) {
        // Let transfers in flight finish before the pools they read and write are freed.
        let _ = self.wait_io();
    }
}
