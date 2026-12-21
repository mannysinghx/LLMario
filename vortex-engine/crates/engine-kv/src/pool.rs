//! Block storage in memory: host pools, and the interface to tier 0.
//!
//! Every slot of every tier has the same size: the block size rounded up to 4 KiB. With a
//! 4 KiB-aligned base that makes every slot a valid Direct-I/O buffer (invariant 3), so a block
//! is written to and read from NVMe in place, with no bounce copy.

use engine_core::{DIRECT_IO_ALIGN, EngineError, Result, align_up};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;

/// Alignment of a pool's base address: the largest page size the engine runs on (Apple
/// Silicon's 16 KiB), which is also a multiple of the 4 KiB Direct-I/O alignment.
pub const POOL_ALIGN: usize = 16 * 1024;

/// Bytes one slot occupies for blocks of `block_bytes` bytes.
pub fn slot_bytes_for(block_bytes: usize) -> Result<usize> {
    if block_bytes == 0 {
        return Err(EngineError::Config("KV block size is zero".to_owned()));
    }
    align_up(block_bytes as u64, DIRECT_IO_ALIGN)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| EngineError::Config(format!("KV block size {block_bytes} is too large")))
}

/// A zero-initialised, page-aligned array of equally sized slots in host memory.
pub struct HostPool {
    base: NonNull<u8>,
    slot_bytes: usize,
    slots: u32,
    total_bytes: usize,
    pinned: bool,
}

// SAFETY: the pool owns its allocation outright and hands out references tied to `&self` or
// `&mut self`; nothing about it is bound to the thread that created it.
unsafe impl Send for HostPool {}

impl HostPool {
    /// Allocates `slots` slots for blocks of `block_bytes` bytes. With `pin`, the memory is
    /// locked into RAM (`mlock`), and failing to lock it is an error, never a quiet downgrade.
    /// A pool of zero slots allocates nothing.
    pub fn new(slots: u32, block_bytes: usize, pin: bool) -> Result<Self> {
        let slot_bytes = slot_bytes_for(block_bytes)?;
        let total_bytes = slot_bytes
            .checked_mul(slots as usize)
            .filter(|&bytes| bytes <= isize::MAX as usize - POOL_ALIGN)
            .ok_or_else(|| {
                EngineError::Config(format!(
                    "a pool of {slots} slots of {slot_bytes} bytes is too large"
                ))
            })?;
        if total_bytes == 0 {
            return Ok(HostPool {
                base: NonNull::dangling(),
                slot_bytes,
                slots,
                total_bytes,
                pinned: false,
            });
        }
        let layout = Layout::from_size_align(total_bytes, POOL_ALIGN).map_err(|e| {
            EngineError::Config(format!(
                "a pool of {total_bytes} bytes cannot be laid out: {e}"
            ))
        })?;
        // SAFETY: `layout` has a non-zero size.
        let base =
            NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or_else(|| EngineError::Backend {
                backend: "KV host pool",
                reason: format!("out of memory allocating {total_bytes} bytes"),
            })?;
        let mut pool = HostPool {
            base,
            slot_bytes,
            slots,
            total_bytes,
            pinned: false,
        };
        if pin {
            // SAFETY: the range is the allocation made above.
            let rc = unsafe { libc::mlock(pool.base.as_ptr().cast(), total_bytes) };
            if rc != 0 {
                return Err(EngineError::Backend {
                    backend: "KV host pool",
                    reason: format!(
                        "cannot pin {total_bytes} bytes in RAM (mlock): {}",
                        std::io::Error::last_os_error()
                    ),
                });
            }
            pool.pinned = true;
        }
        Ok(pool)
    }

    pub fn slots(&self) -> u32 {
        self.slots
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn is_pinned(&self) -> bool {
        self.pinned
    }

    /// Address of a slot.
    ///
    /// # Panics
    /// If `slot` is out of range.
    pub fn slot_ptr(&self, slot: u32) -> NonNull<u8> {
        assert!(
            slot < self.slots,
            "slot {slot} of a {}-slot pool",
            self.slots
        );
        // SAFETY: `slot < slots`, so the offset is inside the allocation.
        unsafe { self.base.add(slot as usize * self.slot_bytes) }
    }

    pub fn slot(&self, slot: u32) -> &[u8] {
        // SAFETY: the slot is inside the allocation, which was zero-initialised, and the
        // returned borrow of `self` keeps the pool alive.
        unsafe { std::slice::from_raw_parts(self.slot_ptr(slot).as_ptr(), self.slot_bytes) }
    }

    pub fn slot_mut(&mut self, slot: u32) -> &mut [u8] {
        // SAFETY: as in `slot`, and `&mut self` makes the borrow exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.slot_ptr(slot).as_ptr(), self.slot_bytes) }
    }

    /// Copies slot `src` over slot `dst`.
    pub fn copy_slot(&mut self, src: u32, dst: u32) {
        if src != dst {
            // SAFETY: both slots are in range (checked by `slot_ptr`) and, being different
            // slots, do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.slot_ptr(src).as_ptr(),
                    self.slot_ptr(dst).as_ptr(),
                    self.slot_bytes,
                );
            }
        }
    }
}

impl Drop for HostPool {
    fn drop(&mut self) {
        if self.total_bytes == 0 {
            return;
        }
        if self.pinned {
            // SAFETY: the range is the allocation this pool locked in `new`.
            unsafe { libc::munlock(self.base.as_ptr().cast(), self.total_bytes) };
        }
        let layout = Layout::from_size_align(self.total_bytes, POOL_ALIGN)
            .expect("the layout was valid when the pool was allocated");
        // SAFETY: `base` came from `alloc_zeroed` with this layout and is freed once.
        unsafe { dealloc(self.base.as_ptr(), layout) };
    }
}

/// Tier 0: the memory a compute kernel reads KV blocks from.
///
/// The cache moves whole blocks in and out through this trait and never looks at their
/// contents. Phase 3's backends implement it over their KV pool; [`HostTier0`] is the host
/// memory implementation used by the CPU backend and by this crate's tests.
///
/// The calls are synchronous. A backend whose copies are asynchronous (the specification's
/// `copy_kv_block_async` and `poll_fence`) must complete the copy before returning until the
/// trait grows a fence; see the progress document.
pub trait Tier0Store: Send {
    fn num_slots(&self) -> u32;

    /// Bytes per slot: the block size rounded up to 4 KiB (see [`slot_bytes_for`]).
    fn slot_bytes(&self) -> usize;

    /// Copies a block from host memory into `slot`. `src` is `slot_bytes()` long.
    fn upload(&mut self, slot: u32, src: &[u8]) -> Result<()>;

    /// Copies the block in `slot` to host memory. `dst` is `slot_bytes()` long.
    fn download(&mut self, slot: u32, dst: &mut [u8]) -> Result<()>;

    /// Copies the block in slot `src` over slot `dst` (copy-on-write of a shared tail).
    fn copy(&mut self, src: u32, dst: u32) -> Result<()>;

    /// The host address of `slot` if tier 0 is ordinary host-visible memory (unified memory, or
    /// the CPU backend): 4 KiB-aligned, valid for `slot_bytes()` bytes and fixed for the store's
    /// lifetime. NVMe transfers then read and write the slot directly. `None` for device memory;
    /// every slot of a store answers alike.
    fn host_ptr(&self, slot: u32) -> Option<NonNull<u8>>;
}

/// Tier 0 in host memory.
pub struct HostTier0 {
    pool: HostPool,
    host_visible: bool,
}

impl HostTier0 {
    /// Tier 0 as unified memory: NVMe transfers go straight to and from its slots.
    pub fn unified(slots: u32, block_bytes: usize) -> Result<Self> {
        Ok(HostTier0 {
            pool: HostPool::new(slots, block_bytes, false)?,
            host_visible: true,
        })
    }

    /// Tier 0 standing in for device memory: it does not reveal its addresses, so every block
    /// must enter and leave through `upload` and `download`, as on a discrete GPU.
    pub fn discrete(slots: u32, block_bytes: usize) -> Result<Self> {
        Ok(HostTier0 {
            pool: HostPool::new(slots, block_bytes, false)?,
            host_visible: false,
        })
    }

    /// A slot's bytes, for whatever computes or checks KV data.
    pub fn slot(&self, slot: u32) -> &[u8] {
        self.pool.slot(slot)
    }

    pub fn slot_mut(&mut self, slot: u32) -> &mut [u8] {
        self.pool.slot_mut(slot)
    }
}

impl Tier0Store for HostTier0 {
    fn num_slots(&self) -> u32 {
        self.pool.slots()
    }

    fn slot_bytes(&self) -> usize {
        self.pool.slot_bytes()
    }

    fn upload(&mut self, slot: u32, src: &[u8]) -> Result<()> {
        self.pool.slot_mut(slot).copy_from_slice(src);
        Ok(())
    }

    fn download(&mut self, slot: u32, dst: &mut [u8]) -> Result<()> {
        dst.copy_from_slice(self.pool.slot(slot));
        Ok(())
    }

    fn copy(&mut self, src: u32, dst: u32) -> Result<()> {
        self.pool.copy_slot(src, dst);
        Ok(())
    }

    fn host_ptr(&self, slot: u32) -> Option<NonNull<u8>> {
        self.host_visible.then(|| self.pool.slot_ptr(slot))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_are_page_sized_aligned_and_zeroed() {
        assert_eq!(slot_bytes_for(1).unwrap(), 4096);
        assert_eq!(slot_bytes_for(4096).unwrap(), 4096);
        assert_eq!(slot_bytes_for(6000).unwrap(), 8192);
        assert!(slot_bytes_for(0).is_err());

        let mut pool = HostPool::new(5, 6000, false).unwrap();
        assert_eq!((pool.slots(), pool.slot_bytes()), (5, 8192));
        assert_eq!(pool.slot_ptr(0).as_ptr() as usize % POOL_ALIGN, 0);
        for slot in 0..5 {
            let address = pool.slot_ptr(slot).as_ptr() as u64;
            engine_core::ensure_direct_io_aligned("slot address", address).unwrap();
            assert!(pool.slot(slot).iter().all(|&b| b == 0));
        }
        pool.slot_mut(3).fill(0xA5);
        pool.slot_mut(3)[8191] = 0x5A;
        assert!(pool.slot(2).iter().all(|&b| b == 0), "slots do not overlap");
        assert!(pool.slot(4).iter().all(|&b| b == 0));
        pool.copy_slot(3, 0);
        assert_eq!(pool.slot(0), pool.slot(3));
        pool.copy_slot(3, 3);
        assert_eq!(pool.slot(3)[8191], 0x5A);
    }

    #[test]
    fn an_empty_pool_allocates_nothing() {
        let pool = HostPool::new(0, 4096, true).unwrap();
        assert_eq!(pool.slots(), 0);
        assert!(!pool.is_pinned());
    }

    #[test]
    #[should_panic(expected = "slot 2 of a 2-slot pool")]
    fn out_of_range_slots_panic() {
        HostPool::new(2, 4096, false).unwrap().slot(2);
    }

    #[test]
    fn absurd_sizes_are_configuration_errors() {
        let err = HostPool::new(u32::MAX, usize::MAX / 2, false)
            .err()
            .unwrap();
        assert!(matches!(err, EngineError::Config(_)), "{err}");
    }

    #[test]
    fn pinning_locks_the_pool_or_fails_loudly() {
        // 64 KiB is within any sane RLIMIT_MEMLOCK; both CI platforms report "unlimited".
        let pool = HostPool::new(16, 4096, true).unwrap();
        assert!(pool.is_pinned());
        // A request far beyond physical memory must be refused with an error, not granted
        // unpinned. (The allocation itself is lazy, so it is the lock that fails.)
        if let Err(err) = HostPool::new(1 << 20, 1 << 30, true) {
            assert!(
                matches!(err, EngineError::Backend { .. } | EngineError::Config(_)),
                "{err}"
            );
        } else {
            panic!("pinning an exabyte cannot succeed");
        }
    }

    #[test]
    fn host_tier0_moves_whole_blocks() {
        let mut unified = HostTier0::unified(4, 5000).unwrap();
        let mut discrete = HostTier0::discrete(4, 5000).unwrap();
        assert_eq!(unified.slot_bytes(), 8192);
        assert!(unified.host_ptr(1).is_some());
        assert!(discrete.host_ptr(1).is_none());

        let block: Vec<u8> = (0..8192u32).map(|i| (i * 7 + 3) as u8).collect();
        for store in [&mut unified, &mut discrete] {
            store.upload(2, &block).unwrap();
            store.copy(2, 0).unwrap();
            let mut back = vec![0u8; 8192];
            store.download(0, &mut back).unwrap();
            assert_eq!(back, block);
            assert!(store.slot(1).iter().all(|&b| b == 0));
        }
        // The address `host_ptr` reports is where the data is.
        let address = unified.host_ptr(2).unwrap().as_ptr().cast_const();
        assert_eq!(address, unified.slot(2).as_ptr());
    }
}
