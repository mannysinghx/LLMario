//! The KV pool in device memory, and the copies between it and host memory.
//!
//! A discrete GPU's memory is not the host's, so a block reaches the pool, and leaves it, by a
//! copy command: the block goes through a staging buffer in host memory, and the copy runs on
//! the transfer queue, which on a device with a queue of its own for that does not wait behind
//! compute batches. Each copy has a fence, which is what [`ComputeBackend::poll_fence`]
//! reports.
//!
//! [`ComputeBackend::poll_fence`]: crate::ComputeBackend::poll_fence

use super::gpu::{Buf, Core, Place, fault, lock, vk_fault};
use crate::batch::check_slot;
use ash::vk;
use engine_core::{EngineError, Result};
use engine_kv::{Tier0Store, slot_bytes_for};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

/// Copies that can be under way at once. One more waits for the oldest to finish.
const TICKETS: usize = 8;

/// Where a block read from the pool goes once its copy has finished.
struct ReadInto {
    dst: *mut u8,
    len: usize,
}

/// One copy: its command buffer, its fence, and the staging buffer the block passes through.
struct Ticket {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    staging: Buf,
    /// The fence id handed out for the copy this ticket is doing; 0 when it is free.
    id: u64,
    read_into: Option<ReadInto>,
}

struct Transfers {
    cmd_pool: vk::CommandPool,
    tickets: Vec<Ticket>,
    /// The last id handed out. Ids are never reused, so a fence whose ticket has moved on to
    /// another copy is known to have finished.
    last_id: u64,
}

// SAFETY: `ReadInto::dst` is the only field without the auto trait. It is host memory that the
// caller of `read_kv_block_async` promised stays valid for writes, from any thread, until the
// fence is reported signalled; nothing else is thread-bound.
unsafe impl Send for Transfers {}

/// The pool, shared by the backend (whose kernels compute into it) and the cache's tier-0 store
/// (which moves blocks in and out).
pub(super) struct PoolShared {
    core: Arc<Core>,
    pub(super) buf: Buf,
    slots: u32,
    slot_bytes: usize,
    transfers: Mutex<Transfers>,
}

impl PoolShared {
    pub(super) fn new(core: &Arc<Core>, slots: u32, block_bytes: usize) -> Result<PoolShared> {
        let slot_bytes = slot_bytes_for(block_bytes)?;
        let total = slot_bytes
            .checked_mul(slots as usize)
            .filter(|&bytes| bytes > 0 && bytes <= isize::MAX as usize)
            .ok_or_else(|| {
                EngineError::Config(format!(
                    "a KV pool of {slots} slots of {slot_bytes} bytes cannot be allocated"
                ))
            })?;
        let buf = core.alloc(total, Place::Device, true, "KV pool")?;

        let device = &core.device;
        let setup = |e: vk::Result| vk_fault("cannot set up KV block copies", e);
        // SAFETY: a queue family of this device. The pool is owned by `transfers` from the
        // next statement on, whose `Drop` destroys it.
        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(core.plan.transfer_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(setup)?;
        let mut pool = PoolShared {
            core: core.clone(),
            buf,
            slots,
            slot_bytes,
            transfers: Mutex::new(Transfers {
                cmd_pool,
                tickets: Vec::with_capacity(TICKETS),
                last_id: 0,
            }),
        };
        let transfers = pool
            .transfers
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: the command pool was just created and is used only here.
        let cmds = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .command_buffer_count(TICKETS as u32),
            )
        }
        .map_err(setup)?;
        for cmd in cmds {
            let staging = core.alloc(slot_bytes, Place::Staging, true, "KV staging")?;
            // SAFETY: a valid device; the fence is owned by the ticket pushed below.
            let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                .map_err(setup)?;
            transfers.tickets.push(Ticket {
                cmd,
                fence,
                staging,
                id: 0,
                read_into: None,
            });
        }
        // On macOS the standard library's mutex allocates itself the first time it is locked.
        // That happens here, not at the first block copy of the decode loop.
        drop(lock(&pool.transfers));
        Ok(pool)
    }

    pub(super) fn slots(&self) -> u32 {
        self.slots
    }

    pub(super) fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    fn check(&self, slot: u32, len: usize) -> Result<()> {
        check_slot(slot, len, self.slots, self.slot_bytes)
    }

    /// Waits for ticket `t`'s copy and frees the ticket. A block read from the pool is copied
    /// on to where it was asked for, unless `discard`.
    fn finish(&self, transfers: &mut Transfers, t: usize, discard: bool) -> Result<()> {
        let ticket = &mut transfers.tickets[t];
        if ticket.id == 0 {
            return Ok(());
        }
        let device = &self.core.device;
        // SAFETY: the fence belongs to this device and was submitted with when the ticket was
        // given its id.
        let waited = unsafe {
            device
                .wait_for_fences(&[ticket.fence], true, u64::MAX)
                .and_then(|()| device.reset_fences(&[ticket.fence]))
        };
        ticket.id = 0;
        let read_into = ticket.read_into.take();
        waited.map_err(|e| vk_fault("a KV block copy failed", e))?;
        if let (Some(read), false) = (read_into, discard) {
            // SAFETY: the copy into the staging buffer has finished and nothing else uses it
            // (the ticket was busy); `read.len` is at most a slot, which is the staging
            // buffer's size; the destination is valid for writes by the contract of
            // `read_kv_block_async`, whose fence has not been reported signalled yet.
            unsafe { std::ptr::copy_nonoverlapping(ticket.staging.ptr(), read.dst, read.len) };
        }
        Ok(())
    }

    /// A free ticket, waiting for the oldest copy if all are busy.
    fn acquire(&self, transfers: &mut Transfers) -> Result<usize> {
        if let Some(t) = transfers.tickets.iter().position(|t| t.id == 0) {
            return Ok(t);
        }
        let oldest = transfers
            .tickets
            .iter()
            .enumerate()
            .min_by_key(|(_, t)| t.id)
            .map(|(i, _)| i)
            .ok_or_else(|| fault("the KV pool has no copy tickets".to_owned()))?;
        self.finish(transfers, oldest, false)?;
        Ok(oldest)
    }

    /// Records one buffer copy on ticket `t` and submits it. Returns the copy's fence id.
    fn submit(
        &self,
        transfers: &mut Transfers,
        t: usize,
        src: vk::Buffer,
        dst: vk::Buffer,
        region: vk::BufferCopy,
    ) -> Result<u64> {
        let device = &self.core.device;
        let ticket = &mut transfers.tickets[t];
        let cmds = [ticket.cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        // SAFETY: the ticket is free, so its command buffer is not pending and beginning it
        // resets it; the region is inside both buffers (the callers check the slot and the
        // length); the fence is unsignalled; the queue is locked for the submission; and the
        // lock on `transfers` gives exclusive use of the command pool.
        unsafe {
            device
                .begin_command_buffer(
                    ticket.cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .and_then(|()| {
                    device.cmd_copy_buffer(ticket.cmd, src, dst, &[region]);
                    device.end_command_buffer(ticket.cmd)
                })
                .and_then(|()| {
                    let queue = self.core.transfer_queue();
                    device.queue_submit(*queue, &submit, ticket.fence)
                })
        }
        .map_err(|e| vk_fault("cannot submit a KV block copy", e))?;
        transfers.last_id += 1;
        ticket.id = transfers.last_id;
        Ok(ticket.id)
    }

    /// Starts copying `len` bytes at `src` into `slot`.
    ///
    /// # Safety
    /// `src` must be valid for reads of `len` bytes for the duration of the call.
    pub(super) unsafe fn upload(&self, src: *const u8, slot: u32, len: usize) -> Result<u64> {
        self.check(slot, len)?;
        let mut transfers = lock(&self.transfers);
        let t = self.acquire(&mut transfers)?;
        let staging = &transfers.tickets[t].staging;
        // SAFETY: the caller guarantees the source; the staging buffer is a slot long and
        // nothing uses it (the ticket is free).
        unsafe { std::ptr::copy_nonoverlapping(src, staging.ptr(), len) };
        let region = vk::BufferCopy::default()
            .dst_offset(slot as u64 * self.slot_bytes as u64)
            .size(len as u64);
        let (src, dst) = (staging.raw, self.buf.raw);
        self.submit(&mut transfers, t, src, dst, region)
    }

    /// Starts copying `len` bytes of `slot` to `dst`. The bytes arrive when the fence is
    /// polled or waited for, not before.
    ///
    /// # Safety
    /// `dst` must be valid for writes of `len` bytes until the fence has been reported
    /// signalled by [`poll`](Self::poll) or waited for with [`wait`](Self::wait).
    pub(super) unsafe fn download(&self, slot: u32, dst: *mut u8, len: usize) -> Result<u64> {
        self.check(slot, len)?;
        let mut transfers = lock(&self.transfers);
        let t = self.acquire(&mut transfers)?;
        let region = vk::BufferCopy::default()
            .src_offset(slot as u64 * self.slot_bytes as u64)
            .size(len as u64);
        let (src, staging) = (self.buf.raw, transfers.tickets[t].staging.raw);
        let id = self.submit(&mut transfers, t, src, staging, region)?;
        transfers.tickets[t].read_into = Some(ReadInto { dst, len });
        Ok(id)
    }

    /// Copies slot `src` over slot `dst` and waits for it.
    pub(super) fn copy(&self, src: u32, dst: u32) -> Result<()> {
        self.check(src, self.slot_bytes)?;
        self.check(dst, self.slot_bytes)?;
        if src == dst {
            return Ok(());
        }
        let mut transfers = lock(&self.transfers);
        let t = self.acquire(&mut transfers)?;
        let region = vk::BufferCopy::default()
            .src_offset(src as u64 * self.slot_bytes as u64)
            .dst_offset(dst as u64 * self.slot_bytes as u64)
            .size(self.slot_bytes as u64);
        self.submit(&mut transfers, t, self.buf.raw, self.buf.raw, region)?;
        self.finish(&mut transfers, t, false)
    }

    /// Whether the copy with fence `id` has finished. A copy that has is completed here: a
    /// block read from the pool is in its destination when this returns true.
    pub(super) fn poll(&self, id: u64) -> bool {
        let mut transfers = lock(&self.transfers);
        let Some(t) = transfers.tickets.iter().position(|t| t.id == id && id != 0) else {
            // Not under way: finished and its ticket reused or freed, or never issued.
            return true;
        };
        // SAFETY: the fence belongs to this device.
        let signalled = unsafe {
            self.core
                .device
                .get_fence_status(transfers.tickets[t].fence)
        };
        match signalled {
            Ok(false) => false,
            Ok(true) => match self.finish(&mut transfers, t, false) {
                Ok(()) => true,
                Err(e) => {
                    tracing::error!(error = %e, "a KV block copy did not complete");
                    false
                }
            },
            Err(e) => {
                // The device is lost. The copy is never reported as done, because it was
                // not; the next batch or copy returns the error.
                tracing::error!(error = %e, "cannot read the state of a KV block copy");
                false
            }
        }
    }

    /// Waits for the copy with fence `id`.
    pub(super) fn wait(&self, id: u64) -> Result<()> {
        let mut transfers = lock(&self.transfers);
        match transfers.tickets.iter().position(|t| t.id == id && id != 0) {
            Some(t) => self.finish(&mut transfers, t, false),
            None => Ok(()),
        }
    }
}

impl Drop for PoolShared {
    fn drop(&mut self) {
        let mut transfers = lock(&self.transfers);
        for t in 0..transfers.tickets.len() {
            // A read still under way is waited for, not delivered: whoever asked for it is
            // dropping the pool and may have freed the destination.
            let _ = self.finish(&mut transfers, t, true);
        }
        let device = &self.core.device;
        // SAFETY: every copy has finished (or the device is lost, which the wait covers), so
        // the fences and command buffers are not in use.
        unsafe {
            let _ = device.device_wait_idle();
            for ticket in &transfers.tickets {
                device.destroy_fence(ticket.fence, None);
            }
            device.destroy_command_pool(transfers.cmd_pool, None);
        }
    }
}

/// The cache's tier-0 store over a Vulkan backend's KV pool: device memory, so every block
/// enters and leaves by a copy on the transfer queue, and no slot has a host address.
///
/// The store's calls return when the copy is done, as `engine_kv::Tier0Store` requires.
/// What the type docs of [`SharedPool`](crate::SharedPool) say about who may touch a slot
/// holds here too: while a batch runs, the cache does not move the blocks the batch names.
#[derive(Clone)]
pub struct VulkanKvStore {
    pub(super) pool: Arc<PoolShared>,
}

impl VulkanKvStore {
    fn whole_slot(&self, len: usize) -> Result<()> {
        if len != self.pool.slot_bytes {
            return Err(EngineError::Protocol(format!(
                "a block buffer of {len} bytes; pool slots are {} bytes",
                self.pool.slot_bytes
            )));
        }
        Ok(())
    }
}

impl Tier0Store for VulkanKvStore {
    fn num_slots(&self) -> u32 {
        self.pool.slots
    }

    fn slot_bytes(&self) -> usize {
        self.pool.slot_bytes
    }

    fn upload(&mut self, slot: u32, src: &[u8]) -> Result<()> {
        self.whole_slot(src.len())?;
        // SAFETY: `src` is a live slice, read before the call returns.
        let id = unsafe { self.pool.upload(src.as_ptr(), slot, src.len()) }?;
        self.pool.wait(id)
    }

    fn download(&mut self, slot: u32, dst: &mut [u8]) -> Result<()> {
        self.whole_slot(dst.len())?;
        // SAFETY: `dst` is a live exclusive slice, and the copy is waited for before it is
        // released.
        let id = unsafe { self.pool.download(slot, dst.as_mut_ptr(), dst.len()) }?;
        self.pool.wait(id)
    }

    fn copy(&mut self, src: u32, dst: u32) -> Result<()> {
        self.pool.copy(src, dst)
    }

    fn host_ptr(&self, _slot: u32) -> Option<NonNull<u8>> {
        None
    }
}
