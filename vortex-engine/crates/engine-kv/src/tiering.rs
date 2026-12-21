//! Moving blocks between tiers: eviction, NVMe spill and restore, and the watermarks.
//!
//! # The tiers
//!
//! - Tier 0 is what kernels read. A pinned block is always here (or on its way here).
//! - Tier 1, pinned host RAM, exists when tier 0 is device memory. On unified memory it has no
//!   slots and tier 0 spills straight to NVMe.
//! - Tier 2 is `kv_cache.bin`.
//!
//! Only `Cached` blocks (sealed, indexed, pinned by nobody) are ever moved down or dropped, in
//! the order of the tier's eviction heap. A block with a pin, or one being read back
//! (`Prefetching`), is in no heap, so nothing here can touch it (invariant 4).
//!
//! # What waits and what does not
//!
//! Moves between tier 0 and tier 1 are memory copies and happen at once. A write to NVMe is
//! asynchronous: the block is `Evicting` and keeps its RAM slot until the write completes. A
//! read is asynchronous too: the block is `Prefetching` and holds a reserved tier-0 slot.
//! Completions are collected by [`KvCache::poll_io`].
//!
//! Getting a slot for a running sequence never waits for the disk. [`KvCache::take_t0_slot`]
//! uses only steps that finish at once: a free slot, a copy down to tier 1, dropping the RAM
//! copy of a block that is already on NVMe, or deleting a block when there is no lower tier. If
//! none applies the caller gets `KvExhausted` and retries after [`KvCache::maintain`] has
//! written blocks out, which is what the watermarks are for.

use crate::cache::{KvCache, NO_SLOT, Op, OpKind, T0, T1, T2, internal};
use crate::io::{IoCompletion, IoRequest};
use crate::meta::{BlockState, flags};
use crate::pool::Tier0Store;
use engine_core::{EngineError, Result, Watermarks, ensure_direct_io_aligned};
use std::ptr::NonNull;

/// What one call of [`KvCache::maintain`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MaintainReport {
    /// Blocks copied from tier 0 down to tier 1.
    pub moved_to_tier1: u32,
    /// Writes to NVMe started.
    pub spills_started: u32,
    /// RAM copies dropped because the block was already on NVMe.
    pub instant_drops: u32,
    /// Cached blocks deleted because there was no lower tier to move them to.
    pub dropped: u32,
    /// Tier 0 is at its critical watermark and nothing in it can be evicted or is on its way
    /// out: only preempting a sequence (releasing it) will make room.
    pub preempt_needed: bool,
}

impl<T: Tier0Store> KvCache<T> {
    fn has_tier1(&self) -> bool {
        self.tier1.slots() > 0
    }

    /// The tier that blocks evicted from `tier` go to, if any.
    fn lower_tier(&self, tier: u8) -> Option<u8> {
        match tier {
            T0 if self.has_tier1() => Some(T1),
            T0 | T1 if self.nvme.is_some() => Some(T2),
            _ => None,
        }
    }

    fn tier_slots(&self, tier: u8) -> u32 {
        match tier {
            T0 => self.tier0.num_slots(),
            _ => self.tier1.slots(),
        }
    }

    fn free_ram_slot(&mut self, tier: u8, slot: u32) {
        match tier {
            T0 => self.free_t0.push(slot),
            _ => self.free_t1.push(slot),
        }
    }

    /// The host address of a RAM slot, for an NVMe transfer.
    fn ram_ptr(&self, tier: u8, slot: u32) -> Result<NonNull<u8>> {
        match tier {
            T0 => self
                .tier0
                .host_ptr(slot)
                .ok_or_else(|| internal("NVMe transfer on a tier 0 that is not host-visible")),
            _ => Ok(self.tier1.slot_ptr(slot)),
        }
    }

    fn io_error(&self, op: &'static str, source: std::io::Error) -> EngineError {
        let path = self
            .nvme
            .as_ref()
            .map_or_else(Default::default, |n| n.file.path().to_path_buf());
        EngineError::Io { op, path, source }
    }

    // ----- instant steps -----------------------------------------------------------------

    /// A tier-0 slot, obtained without waiting for I/O. `None` if that is not possible now.
    pub(crate) fn take_t0_slot(&mut self) -> Result<Option<u32>> {
        if self.free_t0.is_empty() && !self.evict_instant(T0)? {
            return Ok(None);
        }
        Ok(self.free_t0.pop())
    }

    /// Frees one slot of `tier` by a step that completes at once. Returns whether it did.
    fn evict_instant(&mut self, tier: u8) -> Result<bool> {
        match self.lower_tier(tier) {
            None => {
                let Some(victim) = self.heaps[tier as usize].pop() else {
                    return Ok(false);
                };
                self.drop_cached(victim);
                Ok(true)
            }
            Some(T1) => {
                if self.heaps[0].peek().is_none() {
                    return Ok(false);
                }
                if !self.free_t1.is_empty() || self.evict_instant(T1)? {
                    return self.move_t0_to_t1();
                }
                // Tier 1 cannot take a block now, but a tier-0 block that is already on NVMe
                // can go straight there.
                Ok(self.drop_mirrored_ram_copy(T0))
            }
            Some(_) => Ok(self.drop_mirrored_ram_copy(tier)),
        }
    }

    /// Deletes a cached block (already taken out of its heap): index entry, storage, record.
    fn drop_cached(&mut self, id: u32) {
        self.index.remove(id, &self.metas);
        let meta = &self.metas[id as usize];
        let (tier, slot, lba) = (meta.tier_id(), meta.physical_slot, meta.nvme_lba);
        let mirrored = meta.has(flags::MIRRORED_ON_NVME);
        if tier == T2 || mirrored {
            if let Some(nvme) = self.nvme.as_mut() {
                nvme.free_slots.push(nvme.file.slot_at(lba));
            }
        }
        if tier != T2 {
            self.free_ram_slot(tier, slot);
            if mirrored {
                self.mirrored_resident -= 1;
            }
        }
        self.free_meta(id);
        self.stats.dropped += 1;
    }

    /// Copies tier 0's next victim down to a free tier-1 slot. The caller has checked that
    /// there is a victim and a slot.
    fn move_t0_to_t1(&mut self) -> Result<bool> {
        let (Some(victim), Some(t1)) = (self.heaps[0].peek(), self.free_t1.pop()) else {
            return Ok(false);
        };
        let meta = &self.metas[victim as usize];
        let (t0, depth, tick) = (meta.physical_slot, meta.tree_depth, meta.tick());
        if let Err(e) = self.tier0.download(t0, self.tier1.slot_mut(t1)) {
            self.free_t1.push(t1);
            return Err(e);
        }
        self.heaps[0].remove(victim);
        let meta = &mut self.metas[victim as usize];
        meta.physical_slot = t1;
        meta.set_tier(T1);
        self.free_t0.push(t0);
        self.heaps[1].push(victim, depth, tick);
        self.stats.moved_to_tier1 += 1;
        Ok(true)
    }

    /// Drops the RAM copy of the first cached block of `tier` that is also on NVMe; the block
    /// is then in tier 2. Returns whether there was one.
    fn drop_mirrored_ram_copy(&mut self, tier: u8) -> bool {
        let metas = &self.metas;
        let Some(victim) = self.heaps[tier as usize]
            .first_where(|id| metas[id as usize].has(flags::MIRRORED_ON_NVME))
        else {
            return false;
        };
        let Some(nvme) = self.nvme.as_ref() else {
            return false;
        };
        self.heaps[tier as usize].remove(victim);
        let meta = &mut self.metas[victim as usize];
        let (slot, depth, tick) = (meta.physical_slot, meta.tree_depth, meta.tick());
        meta.physical_slot = nvme.file.slot_at(meta.nvme_lba);
        meta.set_tier(T2);
        self.free_ram_slot(tier, slot);
        self.mirrored_resident -= 1;
        self.heaps[2].push(victim, depth, tick);
        self.stats.instant_drops += 1;
        true
    }

    // ----- NVMe slots --------------------------------------------------------------------

    /// A free slot in `kv_cache.bin`. If none is free, a block in RAM gives up its mirror (which
    /// loses nothing); failing that, the tier-2 block next in eviction order is deleted.
    fn take_nvme_slot(&mut self) -> Option<u32> {
        let nvme = self.nvme.as_mut()?;
        if let Some(slot) = nvme.free_slots.pop() {
            return Some(slot);
        }
        if self.mirrored_resident > 0 {
            let count = self.metas.len() as u32;
            for step in 0..count {
                let id = (nvme.unmirror_cursor + step) % count;
                let meta = &mut self.metas[id as usize];
                let settled = matches!(meta.state(), BlockState::Active | BlockState::Cached);
                if settled && meta.tier_id() != T2 && meta.has(flags::MIRRORED_ON_NVME) {
                    let slot = nvme.file.slot_at(meta.nvme_lba);
                    meta.nvme_lba = 0;
                    meta.clear_flag(flags::MIRRORED_ON_NVME);
                    meta.set_flag(flags::DIRTY);
                    self.mirrored_resident -= 1;
                    nvme.unmirror_cursor = (id + 1) % count;
                    return Some(slot);
                }
            }
        }
        let victim = self.heaps[2].pop()?;
        self.drop_cached(victim);
        self.nvme.as_mut()?.free_slots.pop()
    }

    // ----- demotion ----------------------------------------------------------------------

    /// Moves `tier`'s next victim one tier down, or deletes it if there is no lower tier.
    /// A move to NVMe only starts here. Returns whether anything was done.
    fn demote_one(&mut self, tier: u8, report: &mut MaintainReport) -> Result<bool> {
        let Some(victim) = self.heaps[tier as usize].peek() else {
            return Ok(false);
        };
        match self.lower_tier(tier) {
            None => {
                self.heaps[tier as usize].remove(victim);
                self.drop_cached(victim);
                report.dropped += 1;
                Ok(true)
            }
            Some(T1) => {
                if self.free_t1.is_empty() {
                    return Ok(false);
                }
                let moved = self.move_t0_to_t1()?;
                report.moved_to_tier1 += u32::from(moved);
                Ok(moved)
            }
            Some(_) => {
                if self.metas[victim as usize].has(flags::MIRRORED_ON_NVME) {
                    let dropped = self.drop_mirrored_ram_copy(tier);
                    report.instant_drops += u32::from(dropped);
                    return Ok(dropped);
                }
                let started = self.start_spill(victim, tier)?;
                report.spills_started += u32::from(started);
                Ok(started)
            }
        }
    }

    /// Starts writing cached block `id` of RAM tier `tier` to NVMe. `Ok(false)` if no transfer
    /// or no NVMe slot is available right now.
    fn start_spill(&mut self, id: u32, tier: u8) -> Result<bool> {
        if self.nvme.as_ref().is_none_or(|n| n.free_ops.is_empty()) {
            return Ok(false);
        }
        let src_slot = self.metas[id as usize].physical_slot;
        let buf = self.ram_ptr(tier, src_slot)?;
        ensure_direct_io_aligned("spill buffer address", buf.as_ptr() as u64)?;
        let Some(slot) = self.take_nvme_slot() else {
            return Ok(false);
        };
        let len = self.slot_bytes;
        let nvme = self.nvme.as_mut().expect("checked above");
        let lba = nvme.file.lba(slot);
        let op = nvme.free_ops.pop().expect("checked above");
        let request = IoRequest {
            id: op,
            write: true,
            offset: lba,
            buf: buf.as_ptr(),
            len,
        };
        let submitted = ensure_direct_io_aligned("nvme_lba", lba).and_then(|()| {
            // SAFETY: the buffer is a whole slot of a pool this cache owns. The block is taken
            // out of its heap and marked `Evicting` below, so its slot is neither written nor
            // handed to anyone else until `finish_write` has seen the completion, and the
            // cache's `Drop` waits for transfers before the pools are freed.
            let submitted = unsafe { nvme.engine.submit(request) };
            submitted.map_err(|e| EngineError::io("write", nvme.file.path(), e))
        });
        if let Err(e) = submitted {
            nvme.free_ops.push(op);
            nvme.free_slots.push(slot);
            return Err(e);
        }
        nvme.ops[op as usize] = Some(Op {
            block: id,
            kind: OpKind::Write {
                src_tier: tier,
                src_slot,
            },
        });
        self.heaps[tier as usize].remove(id);
        let meta = &mut self.metas[id as usize];
        meta.nvme_lba = lba;
        meta.set_state(BlockState::Evicting);
        self.evicting[tier as usize] += 1;
        Ok(true)
    }

    // ----- restore -----------------------------------------------------------------------

    /// Submits reads for blocks waiting to come back, as far as transfers and staging buffers
    /// allow.
    pub(crate) fn pump_restores(&mut self) -> Result<()> {
        loop {
            let Some(nvme) = self.nvme.as_mut() else {
                return Ok(());
            };
            let Some(&id) = nvme.pending_restores.front() else {
                return Ok(());
            };
            if nvme.free_ops.is_empty() {
                return Ok(());
            }
            let t0 = self.reserved_t0[id as usize];
            // Unified memory: the read lands in the tier-0 slot itself. Device memory: it lands
            // in a staging buffer and is uploaded when it completes.
            let (buf, staging) = match self.tier0.host_ptr(t0) {
                Some(ptr) => (ptr, NO_SLOT),
                None => match nvme.free_staging.pop() {
                    Some(staging) => (nvme.staging.slot_ptr(staging), staging),
                    None => return Ok(()),
                },
            };
            nvme.pending_restores.pop_front();
            let lba = self.metas[id as usize].nvme_lba;
            let op = nvme.free_ops.pop().expect("checked above");
            let request = IoRequest {
                id: op,
                write: false,
                offset: lba,
                buf: buf.as_ptr(),
                len: self.slot_bytes,
            };
            let submitted = ensure_direct_io_aligned("nvme_lba", lba)
                .and_then(|()| ensure_direct_io_aligned("restore buffer", buf.as_ptr() as u64))
                .and_then(|()| {
                    // SAFETY: the buffer is a whole slot: either the tier-0 slot reserved for
                    // this block, which nothing else uses until `finish_read` publishes it, or
                    // a staging buffer taken from the free list above. Both pools outlive the
                    // transfer (see `start_spill`).
                    let submitted = unsafe { nvme.engine.submit(request) };
                    submitted.map_err(|e| EngineError::io("read", nvme.file.path(), e))
                });
            if let Err(e) = submitted {
                nvme.free_ops.push(op);
                if staging != NO_SLOT {
                    nvme.free_staging.push(staging);
                }
                self.fail_restore(id);
                return Err(e);
            }
            nvme.ops[op as usize] = Some(Op {
                block: id,
                kind: OpKind::Read { staging },
            });
        }
    }

    /// A block could not be read back. It leaves the index, and the sequences waiting for it
    /// see `SeqStatus::Failed`; the block is freed when the last of them lets go.
    fn fail_restore(&mut self, id: u32) {
        let t0 = std::mem::replace(&mut self.reserved_t0[id as usize], NO_SLOT);
        if t0 != NO_SLOT {
            self.free_t0.push(t0);
        }
        self.index.remove(id, &self.metas);
        let meta = &self.metas[id as usize];
        meta.set_flag(flags::FAILED | flags::UNINDEXED);
        meta.set_state(BlockState::Active);
        self.stats.io_errors += 1;
        if meta.refs() == 0 {
            self.free_private(id);
        }
    }

    /// After a transfer: a block in RAM is `Active` if pinned, otherwise `Cached` and evictable.
    fn settle_in_ram(&mut self, id: u32) {
        let meta = &self.metas[id as usize];
        if meta.refs() > 0 {
            meta.set_state(BlockState::Active);
        } else {
            meta.set_state(BlockState::Cached);
            let (tier, depth, tick) = (meta.tier_id(), meta.tree_depth, meta.tick());
            self.heaps[tier as usize].push(id, depth, tick);
        }
    }

    // ----- completions -------------------------------------------------------------------

    fn finish(&mut self, completion: IoCompletion) -> Result<()> {
        let nvme = self
            .nvme
            .as_mut()
            .ok_or_else(|| internal("a completion without an NVMe tier"))?;
        let op = nvme
            .ops
            .get_mut(completion.id as usize)
            .and_then(Option::take)
            .ok_or_else(|| internal("a completion for a transfer that was not started"))?;
        nvme.free_ops.push(completion.id);
        match op.kind {
            OpKind::Write { src_tier, src_slot } => {
                self.finish_write(op.block, src_tier, src_slot, completion.result)
            }
            OpKind::Read { staging } => self.finish_read(op.block, staging, completion.result),
        }
    }

    fn finish_write(
        &mut self,
        id: u32,
        src_tier: u8,
        src_slot: u32,
        result: std::io::Result<()>,
    ) -> Result<()> {
        self.evicting[src_tier as usize] -= 1;
        let meta = &mut self.metas[id as usize];
        // While the write ran, a sequence may have pinned the block, and if it was in tier 1
        // it has been copied up to tier 0 since. Then only the source slot is released here.
        let moved = meta.tier_id() != src_tier || meta.physical_slot != src_slot;
        let lba = meta.nvme_lba;
        let nvme = self.nvme.as_mut().expect("a write implies an NVMe tier");
        let nvme_slot = nvme.file.slot_at(lba);
        if let Err(e) = result {
            // Nothing is lost: the block is still in RAM.
            nvme.free_slots.push(nvme_slot);
            meta.nvme_lba = 0;
            if moved {
                self.free_ram_slot(src_tier, src_slot);
            }
            self.settle_in_ram(id);
            self.stats.io_errors += 1;
            return Err(self.io_error("write", e));
        }
        meta.set_flag(flags::MIRRORED_ON_NVME);
        meta.clear_flag(flags::DIRTY);
        self.stats.spilled += 1;
        if moved {
            self.free_ram_slot(src_tier, src_slot);
            self.mirrored_resident += 1;
            self.settle_in_ram(id);
        } else if meta.refs() > 0 {
            // Pinned while it was being written: it stays, and now has a mirror.
            meta.set_state(BlockState::Active);
            self.mirrored_resident += 1;
        } else {
            let (depth, tick) = (meta.tree_depth, meta.tick());
            meta.physical_slot = nvme_slot;
            meta.set_tier(T2);
            meta.set_state(BlockState::Cached);
            self.free_ram_slot(src_tier, src_slot);
            self.heaps[2].push(id, depth, tick);
        }
        Ok(())
    }

    fn finish_read(&mut self, id: u32, staging: u32, result: std::io::Result<()>) -> Result<()> {
        let t0 = self.reserved_t0[id as usize];
        let nvme = self.nvme.as_mut().expect("a read implies an NVMe tier");
        let mut outcome = result.map_err(|e| EngineError::io("read", nvme.file.path(), e));
        if staging != NO_SLOT {
            if outcome.is_ok() {
                outcome = self.tier0.upload(t0, nvme.staging.slot(staging));
            }
            nvme.free_staging.push(staging);
        }
        if let Err(e) = outcome {
            self.fail_restore(id);
            return Err(e);
        }
        self.reserved_t0[id as usize] = NO_SLOT;
        let meta = &mut self.metas[id as usize];
        meta.physical_slot = t0;
        meta.set_tier(T0);
        // The copy on NVMe is still valid, so the block is now mirrored.
        self.mirrored_resident += 1;
        self.stats.restored += 1;
        self.settle_in_ram(id);
        Ok(())
    }

    fn reap(&mut self, wait: bool) -> Result<()> {
        let Some(nvme) = self.nvme.as_mut() else {
            return Ok(());
        };
        let mut completions = std::mem::take(&mut nvme.completions);
        completions.clear();
        let reaped = nvme.engine.reap(wait, &mut completions);
        let mut first_error = reaped.err().map(|e| self.io_error("wait for", e));
        for completion in completions.drain(..) {
            if let Err(e) = self.finish(completion) {
                first_error.get_or_insert(e);
            }
        }
        if let Some(nvme) = self.nvme.as_mut() {
            nvme.completions = completions;
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Collects finished NVMe transfers and starts queued reads. Never blocks. Call it once per
    /// scheduler iteration.
    ///
    /// An I/O error is returned after every completion has been processed, so the cache is
    /// consistent either way: a failed write leaves its block in RAM, and a failed read marks
    /// its block (see [`SeqStatus::Failed`](crate::SeqStatus::Failed)).
    pub fn poll_io(&mut self) -> Result<()> {
        let reaped = self.reap(false);
        let pumped = self.pump_restores();
        reaped.and(pumped)
    }

    /// Blocks until no NVMe transfer is in flight or queued.
    pub fn wait_io(&mut self) -> Result<()> {
        let mut first_error = None;
        loop {
            let queued_before = self
                .nvme
                .as_ref()
                .map_or(0, |n| n.pending_restores.len() + n.engine.in_flight());
            if let Err(e) = self.pump_restores() {
                first_error.get_or_insert(e);
            }
            let Some(nvme) = self.nvme.as_ref() else {
                break;
            };
            if nvme.engine.in_flight() == 0 {
                if nvme.pending_restores.is_empty() {
                    break;
                }
                // Nothing in flight means every transfer and staging buffer is free, so the
                // pump above must have shortened the queue. If it did not, stop rather than
                // spin.
                if nvme.pending_restores.len() >= queued_before {
                    first_error.get_or_insert(internal("queued restores cannot be submitted"));
                    break;
                }
                continue;
            }
            if let Err(e) = self.reap(true) {
                first_error.get_or_insert(e);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    // ----- watermarks --------------------------------------------------------------------

    /// Applies the watermarks (`CLAUDE.md` §5.1) to the RAM tiers. Call it once per scheduler
    /// iteration.
    ///
    /// - At the **critical** mark, RAM copies of blocks that are already on NVMe are dropped at
    ///   once. If tier 0 is still critical and holds nothing evictable, the report asks for a
    ///   preemption.
    /// - At the **high** mark, cached blocks are moved one tier down (written to NVMe in the
    ///   background) until occupancy, counting blocks already on their way out, is back at the
    ///   **low** mark.
    ///
    /// The NVMe tier has no watermark of its own: deleting a block is instant, so it is done
    /// only when a slot is actually needed.
    pub fn maintain(&mut self) -> Result<MaintainReport> {
        let mut report = MaintainReport::default();
        let polled = self.poll_io();
        let marks = self.cfg.watermarks;

        // Tier 1 first, so that blocks coming down from tier 0 find room.
        for tier in [T1, T0] {
            let slots = u64::from(self.tier_slots(tier));
            if slots == 0 {
                continue;
            }
            if self.nvme.is_some() {
                while Watermarks::reached(u64::from(self.used(tier)), slots, marks.critical_pct)
                    && self.drop_mirrored_ram_copy(tier)
                {
                    report.instant_drops += 1;
                }
            }
            let leaving = |cache: &Self| {
                u64::from(cache.used(tier)).saturating_sub(u64::from(cache.evicting[tier as usize]))
            };
            if Watermarks::reached(leaving(self), slots, marks.high_pct) {
                while leaving(self) * 100 > slots * u64::from(marks.low_pct)
                    && self.demote_one(tier, &mut report)?
                {}
            }
        }

        let t0_slots = u64::from(self.tier0.num_slots());
        report.preempt_needed =
            Watermarks::reached(u64::from(self.used(T0)), t0_slots, marks.critical_pct)
                && self.heaps[0].len() == 0
                && self.evicting[0] == 0;
        polled.map(|()| report)
    }

    /// Deletes every cached block in every tier. Pinned blocks and blocks in transit stay.
    pub fn clear_cached(&mut self) {
        for tier in [T2, T1, T0] {
            while let Some(victim) = self.heaps[tier as usize].pop() {
                self.drop_cached(victim);
            }
        }
    }
}
