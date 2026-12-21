//! The paged KV cache (`CLAUDE.md` §5.1, Phase 2).
//!
//! A model's attention keys and values are stored in fixed-size **blocks** of 16 or 32 tokens.
//! Each block has a 64-byte [`BlockMeta`] record and is named by a chained hash of everything
//! before and in it, so two sequences that start with the same tokens find, and share, the same
//! blocks.
//!
//! - [`KvCache`]: sequences, prefix sharing, copy-on-write forking, and the three tiers (tier 0
//!   that kernels read, pinned host RAM, and `kv_cache.bin` on NVMe) with leaf-first LRU
//!   eviction and watermarks.
//! - [`HashDomain`]: the chained, salted XXH3-128 block hash.
//! - [`Tier0Store`]: how the cache moves blocks in and out of tier 0; [`HostTier0`] is the host
//!   memory implementation.
//! - [`io`]: the cache file and its asynchronous I/O engines.
//!
//! The cache is owned and driven by one thread, the control plane. It never blocks on the disk
//! unless asked to ([`KvCache::wait_io`]), and after construction it does not allocate.

#[cfg(not(unix))]
compile_error!(
    "engine-kv supports unix targets only: its NVMe tier is written for O_DIRECT (Linux) and \
     F_NOCACHE (macOS)"
);

mod audit;
mod cache;
mod hash;
mod heap;
mod index;
pub mod io;
mod meta;
mod pool;
mod tiering;

pub use cache::{KvCache, KvConfig, KvStats, KvUsage, NO_SLOT, NvmeConfig, SeqId, SeqStatus};
pub use hash::{HashDomain, MAX_BLOCK_TOKENS};
pub use meta::{BlockMeta, BlockState, Tier, flags};
pub use pool::{HostPool, HostTier0, POOL_ALIGN, Tier0Store, slot_bytes_for};
pub use tiering::MaintainReport;
