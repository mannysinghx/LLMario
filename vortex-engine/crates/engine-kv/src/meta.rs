//! `BlockMeta`: the 64-byte record the cache keeps for every KV block (`CLAUDE.md` §5.1).
//!
//! The struct is the specification's, field for field. The assertions below it fail the build if
//! its size, alignment or any field offset ever changes (invariant 2).

use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};

#[derive(Debug, Default)]
#[repr(C, align(64))]
pub struct BlockMeta {
    /// Chained XXH3-128 hash of the block's prefix; 0 = unsealed tail.
    pub hash: u128,
    /// Hash of the preceding block (the domain's root hash for a sequence's first block).
    pub parent_hash: u128,
    /// Sequences pinning this block.
    pub ref_count: AtomicU32,
    /// Slot index in the current tier.
    pub physical_slot: u32,
    /// 4 KiB-aligned offset in `kv_cache.bin`; 0 = the block has no place on NVMe.
    pub nvme_lba: u64,
    /// Scheduler tick of the last use.
    pub last_access_tick: AtomicU64,
    /// A [`Tier`].
    pub tier: AtomicU8,
    /// A [`BlockState`].
    pub state: AtomicU8,
    /// Distance from the root in blocks (a sequence's first block has depth 1).
    pub tree_depth: u16,
    /// [`flags`].
    pub flags: AtomicU8,
    pub _pad: [u8; 3],
}

const _: () = assert!(size_of::<BlockMeta>() == 64);
const _: () = assert!(align_of::<BlockMeta>() == 64);
const _: () = {
    assert!(offset_of!(BlockMeta, hash) == 0);
    assert!(offset_of!(BlockMeta, parent_hash) == 16);
    assert!(offset_of!(BlockMeta, ref_count) == 32);
    assert!(offset_of!(BlockMeta, physical_slot) == 36);
    assert!(offset_of!(BlockMeta, nvme_lba) == 40);
    assert!(offset_of!(BlockMeta, last_access_tick) == 48);
    assert!(offset_of!(BlockMeta, tier) == 56);
    assert!(offset_of!(BlockMeta, state) == 57);
    assert!(offset_of!(BlockMeta, tree_depth) == 58);
    assert!(offset_of!(BlockMeta, flags) == 60);
    assert!(offset_of!(BlockMeta, _pad) == 61);
};

/// Where a block's data is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Tier {
    /// VRAM, or unified memory on Apple Silicon. The only tier a kernel can read.
    Gpu = 0,
    /// Pinned host RAM.
    PinnedRam = 1,
    /// `kv_cache.bin`.
    Nvme = 2,
}

/// What is happening to a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BlockState {
    /// The record is unused.
    Free = 0,
    /// Pinned by at least one sequence, and no transfer is in flight.
    Active = 1,
    /// Sealed, indexed and unpinned: kept for a later prefix match, and the only state from
    /// which a block is evicted.
    Cached = 2,
    /// Being read back from NVMe. Never evicted (invariant 4).
    Prefetching = 3,
    /// Being written to NVMe. Its memory is not reused until the write has finished.
    Evicting = 4,
}

impl Tier {
    pub fn from_u8(value: u8) -> Option<Tier> {
        match value {
            0 => Some(Tier::Gpu),
            1 => Some(Tier::PinnedRam),
            2 => Some(Tier::Nvme),
            _ => None,
        }
    }
}

impl BlockState {
    pub fn from_u8(value: u8) -> Option<BlockState> {
        match value {
            0 => Some(BlockState::Free),
            1 => Some(BlockState::Active),
            2 => Some(BlockState::Cached),
            3 => Some(BlockState::Prefetching),
            4 => Some(BlockState::Evicting),
            _ => None,
        }
    }
}

/// Bits of [`BlockMeta::flags`]. Bits 0 and 1 are the specification's; bits 2 and 3 are this
/// implementation's.
pub mod flags {
    /// The block's data is not on NVMe.
    pub const DIRTY: u8 = 1 << 0;
    /// A valid copy of the block is on NVMe at `nvme_lba`. A block in the NVMe tier always has
    /// this set; a block in RAM with it set can be dropped from RAM without a write.
    pub const MIRRORED_ON_NVME: u8 = 1 << 1;
    /// Sealed but not in the prefix index: a private copy of a block whose indexed twin could
    /// not be shared when this one was sealed. Freed when its sequence lets go of it.
    pub const UNINDEXED: u8 = 1 << 2;
    /// The block could not be read back from NVMe. Sequences holding it can never run and must
    /// be released.
    pub const FAILED: u8 = 1 << 3;
}

// The cache is the only writer of the slab and holds it by `&mut`, so `Relaxed` is enough for
// every access here. The fields are atomics because the specification's struct says so.
impl BlockMeta {
    pub fn refs(&self) -> u32 {
        self.ref_count.load(Ordering::Relaxed)
    }

    pub(crate) fn set_refs(&self, refs: u32) {
        self.ref_count.store(refs, Ordering::Relaxed);
    }

    pub fn tier_id(&self) -> u8 {
        self.tier.load(Ordering::Relaxed)
    }

    pub fn tier(&self) -> Tier {
        Tier::from_u8(self.tier_id()).expect("the cache stores only valid tiers")
    }

    pub(crate) fn set_tier(&self, tier: u8) {
        self.tier.store(tier, Ordering::Relaxed);
    }

    pub fn state(&self) -> BlockState {
        BlockState::from_u8(self.state.load(Ordering::Relaxed))
            .expect("the cache stores only valid states")
    }

    pub(crate) fn set_state(&self, state: BlockState) {
        self.state.store(state as u8, Ordering::Relaxed);
    }

    pub fn flag_bits(&self) -> u8 {
        self.flags.load(Ordering::Relaxed)
    }

    pub fn has(&self, flag: u8) -> bool {
        self.flag_bits() & flag != 0
    }

    pub(crate) fn set_flag(&self, flag: u8) {
        self.flags.fetch_or(flag, Ordering::Relaxed);
    }

    pub(crate) fn clear_flag(&self, flag: u8) {
        self.flags.fetch_and(!flag, Ordering::Relaxed);
    }

    pub fn tick(&self) -> u64 {
        self.last_access_tick.load(Ordering::Relaxed)
    }

    pub(crate) fn set_tick(&self, tick: u64) {
        self.last_access_tick.store(tick, Ordering::Relaxed);
    }

    /// Whether the block has been sealed (all its tokens computed and its hash fixed).
    pub fn is_sealed(&self) -> bool {
        self.hash != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_default_record_is_free_and_all_zero() {
        let meta = BlockMeta::default();
        assert_eq!(meta.state(), BlockState::Free);
        assert_eq!(meta.tier(), Tier::Gpu);
        assert_eq!(meta.refs(), 0);
        assert!(!meta.is_sealed());
        // SAFETY: BlockMeta is repr(C) with explicit padding, so all 64 bytes are initialised.
        let bytes: [u8; 64] = unsafe { std::mem::transmute(meta) };
        assert_eq!(bytes, [0u8; 64]);
    }

    #[test]
    fn a_slab_is_an_array_of_cache_lines() {
        let slab: Box<[BlockMeta]> = (0..5).map(|_| BlockMeta::default()).collect();
        assert_eq!(size_of_val(&*slab), 5 * 64);
        for meta in slab.iter() {
            assert_eq!(std::ptr::from_ref(meta) as usize % 64, 0);
        }
    }

    #[test]
    fn states_tiers_and_flags_round_trip() {
        for state in [
            BlockState::Free,
            BlockState::Active,
            BlockState::Cached,
            BlockState::Prefetching,
            BlockState::Evicting,
        ] {
            assert_eq!(BlockState::from_u8(state as u8), Some(state));
        }
        assert_eq!(BlockState::from_u8(5), None);
        for tier in [Tier::Gpu, Tier::PinnedRam, Tier::Nvme] {
            assert_eq!(Tier::from_u8(tier as u8), Some(tier));
        }
        assert_eq!(Tier::from_u8(3), None);
        // The specification fixes these numbers.
        assert_eq!(
            (
                BlockState::Free as u8,
                BlockState::Active as u8,
                BlockState::Cached as u8,
                BlockState::Prefetching as u8,
                BlockState::Evicting as u8
            ),
            (0, 1, 2, 3, 4)
        );
        assert_eq!((flags::DIRTY, flags::MIRRORED_ON_NVME), (1, 2));

        let meta = BlockMeta::default();
        meta.set_flag(flags::DIRTY | flags::UNINDEXED);
        meta.clear_flag(flags::DIRTY);
        assert!(meta.has(flags::UNINDEXED) && !meta.has(flags::DIRTY));
        assert_eq!(meta.flag_bits(), flags::UNINDEXED);
    }
}
