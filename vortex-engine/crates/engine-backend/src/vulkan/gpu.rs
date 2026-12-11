//! The Vulkan objects the backend uses: the device and its queues, the kernels, buffers, and
//! one command buffer per batch.

use super::NAME;
use ash::vk;
use engine_core::{EngineError, Result};
use gpu_allocator::vulkan::{
    Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc,
};
use gpu_allocator::{AllocationSizes, AllocatorDebugSettings, MemoryLocation};
use std::cell::Cell;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The kernels, in the order of [`KERNELS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kernel {
    Norm,
    Rope,
    KvStore,
    Attention,
    Swiglu,
    /// Run only by this module's test of the device's half-float conversions.
    #[cfg_attr(not(test), allow(dead_code))]
    HalfSelftest,
    GemvF32,
    GemvF16,
    GemvBf16,
    GemvQ4_0,
    GemvQ5_0,
    GemvQ8_0,
    GemvQ4K,
    GemvQ6K,
    /// Run once when a backend starts: see [`Gpu::loop_budget`].
    LoopSelftest,
}

/// Rounds [`Gpu::loop_budget`] asks one loop for. More than any kernel needs for a context
/// that fits a 32-bit position table, and a few milliseconds on any device.
pub(super) const LOOP_PROBE: u32 = 1 << 22;

pub(super) struct KernelDef {
    pub(super) name: &'static str,
    /// The compiled kernel: `shaders/vulkan/spv/<name>.spv`, which `scripts/build-shaders.sh`
    /// writes from the `.comp` sources and checks against them.
    spirv: &'static [u8],
    /// Storage buffers the kernel binds, at bindings 0, 1, ...
    buffers: usize,
    /// Bytes of its push-constant block.
    params: u32,
    /// Invocations per work group along x (`local_size_x`); y and z are 1.
    local_x: u32,
}

macro_rules! kernel {
    ($name:literal, $buffers:literal, $params:literal, $local_x:literal) => {
        KernelDef {
            name: $name,
            spirv: include_bytes!(concat!("../../../../shaders/vulkan/spv/", $name, ".spv")),
            buffers: $buffers,
            params: $params,
            local_x: $local_x,
        }
    };
}

pub(super) const KERNELS: [KernelDef; 15] = [
    kernel!("fused_rmsnorm_residual", 4, 24, 1),
    kernel!("rope_inplace", 3, 16, 16),
    kernel!("kv_store", 4, 32, 64),
    kernel!("paged_attention_v1", 6, 44, 1),
    kernel!("swiglu", 2, 8, 64),
    kernel!("half_selftest", 3, 4, 64),
    kernel!("fused_dequant_gemv_f32", 4, 24, 64),
    kernel!("fused_dequant_gemv_f16", 4, 24, 64),
    kernel!("fused_dequant_gemv_bf16", 4, 24, 64),
    kernel!("fused_dequant_gemv_q4_0", 4, 24, 64),
    kernel!("fused_dequant_gemv_q5_0", 4, 24, 64),
    kernel!("fused_dequant_gemv_q8_0", 4, 24, 64),
    kernel!("fused_dequant_gemv_q4_k", 4, 24, 64),
    kernel!("fused_dequant_gemv_q6_k", 4, 24, 64),
    kernel!("loop_selftest", 1, 4, 1),
];

/// Most storage buffers any kernel binds.
const MAX_BUFFERS: usize = 6;

pub(super) fn fault(reason: String) -> EngineError {
    EngineError::Backend {
        backend: NAME,
        reason,
    }
}

pub(super) fn vk_fault(what: &str, code: vk::Result) -> EngineError {
    fault(format!("{what}: {code}"))
}

/// Locks a mutex whose holder cannot leave the data half-changed: a panic while it is held
/// leaves only Vulkan handles behind, which stay valid.
pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The words of a SPIR-V module, after the checks that need no device. A module that fails
/// them is [`EngineError::ShaderCompile`]: handing a driver bytes that are not SPIR-V is
/// undefined behaviour in Vulkan, not an error it reports.
fn spirv_words(kernel: &str, bytes: &[u8]) -> Result<Vec<u32>> {
    let bad = |log: String| EngineError::ShaderCompile {
        kernel: kernel.to_owned(),
        log,
    };
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return Err(bad(format!("{} bytes is not a SPIR-V module", bytes.len())));
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != 0x0723_0203 {
        return Err(bad("the SPIR-V magic number is missing".to_owned()));
    }
    let (major, minor) = ((words[1] >> 16) & 0xFF, (words[1] >> 8) & 0xFF);
    if (major, minor) > (1, 6) {
        return Err(bad(format!(
            "SPIR-V {major}.{minor}; Vulkan 1.3 takes up to 1.6"
        )));
    }
    Ok(words)
}

/// Which queue copies KV blocks between host and device memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferQueue {
    /// A queue of a family that does transfers only: what discrete GPUs offer for copies that
    /// should not wait behind compute work.
    Dedicated,
    /// A queue of its own, of a family that also computes or draws.
    Separate,
    /// The compute queue: the device has no other. Copies wait behind batches.
    Shared,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct QueuePlan {
    pub(super) compute_family: u32,
    pub(super) transfer_family: u32,
    /// Index of the transfer queue in its family.
    pub(super) transfer_index: u32,
    pub(super) transfer: TransferQueue,
}

/// Chooses the compute queue and the transfer queue from a device's queue families
/// (`(flags, queue count)` each). `None` if no family computes.
pub(super) fn choose_queues(families: &[(vk::QueueFlags, u32)]) -> Option<QueuePlan> {
    let has = |flags: vk::QueueFlags, want: vk::QueueFlags| flags.contains(want);
    let usable = families
        .iter()
        .enumerate()
        .filter(|(_, (_, count))| *count > 0)
        .map(|(i, (flags, count))| (i as u32, *flags, *count));
    // Compute: a family that does not also draw, if there is one, so that the engine does not
    // share a queue with a desktop's rendering.
    let compute = usable
        .clone()
        .filter(|(_, f, _)| has(*f, vk::QueueFlags::COMPUTE))
        .min_by_key(|(_, f, _)| has(*f, vk::QueueFlags::GRAPHICS))?;
    let work = vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS;
    let dedicated = usable.clone().find(|(i, f, _)| {
        *i != compute.0 && has(*f, vk::QueueFlags::TRANSFER) && !f.intersects(work)
    });
    // Compute and graphics queues can always copy buffers, whether or not they say so.
    let other = usable
        .clone()
        .find(|(i, f, _)| *i != compute.0 && f.intersects(work | vk::QueueFlags::TRANSFER));
    let (transfer_family, transfer_index, transfer) = if let Some((family, _, _)) = dedicated {
        (family, 0, TransferQueue::Dedicated)
    } else if let Some((family, _, _)) = other {
        (family, 0, TransferQueue::Separate)
    } else if compute.2 >= 2 {
        (compute.0, 1, TransferQueue::Separate)
    } else {
        (compute.0, 0, TransferQueue::Shared)
    };
    Some(QueuePlan {
        compute_family: compute.0,
        transfer_family,
        transfer_index,
        transfer,
    })
}

/// Where a buffer's memory is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Place {
    /// Device memory, which the host does not address.
    Device,
    /// Memory the host writes and kernels read in place (index arrays, small tables).
    Shared,
    /// Host memory that only copy commands touch on the device side.
    Staging,
}

/// Which queue a one-off command goes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Which {
    Compute,
    Transfer,
}

/// The device, its queues and its memory allocator: what the backend, its buffers and the KV
/// pool's store all hold on to. Dropped when the last of them is.
pub(super) struct Core {
    // Loaded library of the Vulkan loader; must outlive the instance, and does: fields are
    // dropped after `Drop::drop` has destroyed the instance.
    _entry: ash::Entry,
    instance: ash::Instance,
    pub(super) device: ash::Device,
    allocator: Mutex<ManuallyDrop<Allocator>>,
    compute_queue: Mutex<vk::Queue>,
    /// `None` when copies share the compute queue.
    transfer_queue: Option<Mutex<vk::Queue>>,
    pub(super) plan: QueuePlan,
    /// Most bytes of a buffer a kernel can bind (`maxStorageBufferRange`).
    max_range: u64,
    /// Most work groups of one dispatch, per dimension.
    max_groups: [u32; 3],
    name: String,
    software: bool,
}

impl Core {
    /// Opens the best Vulkan 1.3 device of this machine: a discrete GPU before an integrated
    /// one, before a virtual one, before a software implementation.
    ///
    /// The Vulkan loader is found the way the system finds libraries, or at the path in the
    /// environment variable `VORTEX_VULKAN_LOADER` if it is set.
    pub(super) fn open() -> Result<Arc<Core>> {
        let loader = std::env::var_os("VORTEX_VULKAN_LOADER");
        // SAFETY: loading the Vulkan loader runs its initialisation code, as loading any
        // library does; the path, when given, is the operator's choice. The library stays
        // loaded for as long as `Core` lives.
        let entry = unsafe {
            match &loader {
                Some(path) => ash::Entry::load_from(path),
                None => ash::Entry::load(),
            }
        }
        .map_err(|e| EngineError::Unsupported(format!("no Vulkan loader on this machine: {e}")))?;

        // SAFETY: a valid entry; no layer is named.
        let extensions = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|e| vk_fault("cannot list the Vulkan instance extensions", e))?;
        // Implementations that are not fully conformant (MoltenVK, over Metal) are listed
        // only when asked for.
        let portability = ash::khr::portability_enumeration::NAME;
        let has_portability = extensions
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(portability));
        let names = [portability.as_ptr()];
        let app = vk::ApplicationInfo::default()
            .application_name(c"vortex-engine")
            .api_version(vk::API_VERSION_1_3);
        let mut info = vk::InstanceCreateInfo::default().application_info(&app);
        if has_portability {
            info = info
                .enabled_extension_names(&names)
                .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }
        // SAFETY: `info` and everything it points to live until the call returns.
        let instance = unsafe { entry.create_instance(&info, None) }
            .map_err(|e| vk_fault("cannot create a Vulkan 1.3 instance", e))?;

        let chosen = Self::choose_device(&instance);
        let (physical, plan, properties) = match chosen {
            Ok(found) => found,
            Err(e) => {
                // SAFETY: nothing was created from the instance.
                unsafe { instance.destroy_instance(None) };
                return Err(e);
            }
        };
        let name = properties
            .device_name_as_c_str()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "unnamed device".to_owned());
        let software = properties.device_type == vk::PhysicalDeviceType::CPU;

        let built = Self::create_device(&instance, physical, &plan);
        let device = match built {
            Ok(device) => device,
            Err(e) => {
                // SAFETY: the device was not created.
                unsafe { instance.destroy_instance(None) };
                return Err(e);
            }
        };
        const MB: u64 = 1 << 20;
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device: physical,
            debug_settings: AllocatorDebugSettings::default(),
            buffer_device_address: false,
            // The library's default is blocks of 256 MB, which a small model would never
            // fill. Buffers larger than a block (weights, the KV pool) get memory of their own.
            allocation_sizes: AllocationSizes::new(32 * MB, 8 * MB),
        });
        let allocator = match allocator {
            Ok(allocator) => allocator,
            Err(e) => {
                // SAFETY: nothing was created from the device; then nothing from the instance.
                unsafe {
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(fault(format!("cannot set up device memory: {e}")));
            }
        };
        // SAFETY: both queues were asked for when the device was created.
        let (compute_queue, transfer_queue) = unsafe {
            (
                device.get_device_queue(plan.compute_family, 0),
                (plan.transfer != TransferQueue::Shared).then(|| {
                    Mutex::new(device.get_device_queue(plan.transfer_family, plan.transfer_index))
                }),
            )
        };

        if software {
            tracing::warn!(
                device = %name,
                "the Vulkan device is a software implementation: kernels run on the CPU"
            );
        }
        if plan.transfer == TransferQueue::Shared {
            tracing::warn!(
                device = %name,
                "the Vulkan device has one queue: KV block copies share it with compute batches"
            );
        }
        tracing::info!(device = %name, transfer_queue = ?plan.transfer, "Vulkan device opened");
        let limits = properties.limits;
        Ok(Arc::new(Core {
            _entry: entry,
            instance,
            device,
            allocator: Mutex::new(ManuallyDrop::new(allocator)),
            compute_queue: Mutex::new(compute_queue),
            transfer_queue,
            plan,
            max_range: u64::from(limits.max_storage_buffer_range),
            max_groups: limits.max_compute_work_group_count,
            name,
            software,
        }))
    }

    fn choose_device(
        instance: &ash::Instance,
    ) -> Result<(vk::PhysicalDevice, QueuePlan, vk::PhysicalDeviceProperties)> {
        // SAFETY: a valid instance.
        let devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| vk_fault("cannot list the Vulkan devices", e))?;
        let mut best: Option<(
            u32,
            vk::PhysicalDevice,
            QueuePlan,
            vk::PhysicalDeviceProperties,
        )> = None;
        let mut seen = Vec::new();
        for physical in devices {
            // SAFETY: `physical` came from this instance.
            let (properties, families) = unsafe {
                (
                    instance.get_physical_device_properties(physical),
                    instance.get_physical_device_queue_family_properties(physical),
                )
            };
            let name = properties
                .device_name_as_c_str()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let version = properties.api_version;
            seen.push(format!(
                "`{name}` (Vulkan {}.{})",
                vk::api_version_major(version),
                vk::api_version_minor(version)
            ));
            if version < vk::API_VERSION_1_3 {
                continue;
            }
            let families: Vec<_> = families
                .iter()
                .map(|f| (f.queue_flags, f.queue_count))
                .collect();
            let Some(plan) = choose_queues(&families) else {
                continue;
            };
            let rank = match properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                vk::PhysicalDeviceType::CPU => 4,
                _ => 3,
            };
            if best.as_ref().is_none_or(|(r, ..)| rank < *r) {
                best = Some((rank, physical, plan, properties));
            }
        }
        match best {
            Some((_, physical, plan, properties)) => Ok((physical, plan, properties)),
            None if seen.is_empty() => Err(EngineError::Unsupported(
                "this machine has no Vulkan device".to_owned(),
            )),
            None => Err(EngineError::Unsupported(format!(
                "no Vulkan 1.3 device with a compute queue; found {}",
                seen.join(", ")
            ))),
        }
    }

    fn create_device(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        plan: &QueuePlan,
    ) -> Result<ash::Device> {
        // SAFETY: `physical` came from this instance.
        let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }
            .map_err(|e| vk_fault("cannot list the device's extensions", e))?;
        // A device that offers this extension requires it to be enabled.
        let subset = ash::khr::portability_subset::NAME;
        let has_subset = extensions
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(subset));
        let names = [subset.as_ptr()];
        let priorities = [1.0f32, 1.0];
        let same_family = plan.transfer_family == plan.compute_family;
        let compute_queues = if same_family && plan.transfer_index == 1 {
            2
        } else {
            1
        };
        let mut queues = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(plan.compute_family)
                .queue_priorities(&priorities[..compute_queues]),
        ];
        if !same_family {
            queues.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(plan.transfer_family)
                    .queue_priorities(&priorities[..1]),
            );
        }
        // The kernels are SPIR-V 1.6, whose way of stating the work-group size needs this
        // feature; every Vulkan 1.3 device has it.
        let mut features = vk::PhysicalDeviceVulkan13Features::default().maintenance4(true);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut features);
        if has_subset {
            info = info.enabled_extension_names(&names);
        }
        // SAFETY: `info` and everything it points to live until the call returns.
        unsafe { instance.create_device(physical, &info, None) }
            .map_err(|e| vk_fault("cannot create the Vulkan device", e))
    }

    pub(super) fn name(&self) -> &str {
        &self.name
    }

    pub(super) fn is_software(&self) -> bool {
        self.software
    }

    /// The queue that copies KV blocks, to submit to while holding the lock.
    pub(super) fn transfer_queue(&self) -> MutexGuard<'_, vk::Queue> {
        lock(self.transfer_queue.as_ref().unwrap_or(&self.compute_queue))
    }

    fn queue(&self, which: Which) -> (MutexGuard<'_, vk::Queue>, u32) {
        match which {
            Which::Compute => (lock(&self.compute_queue), self.plan.compute_family),
            Which::Transfer => (self.transfer_queue(), self.plan.transfer_family),
        }
    }

    /// A buffer of at least `len` bytes; zeroed if `zeroed`.
    pub(super) fn alloc(
        self: &Arc<Core>,
        len: usize,
        place: Place,
        zeroed: bool,
        what: &'static str,
    ) -> Result<Buf> {
        let len = len.max(16).next_multiple_of(4);
        if place != Place::Staging && len as u64 > self.max_range {
            return Err(fault(format!(
                "{what}: a buffer of {len} bytes; `{}` lets a kernel address {} bytes",
                self.name, self.max_range
            )));
        }
        let families = [self.plan.compute_family, self.plan.transfer_family];
        let mut info = vk::BufferCreateInfo::default().size(len as u64).usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        );
        // Both queues touch the weights and the KV pool; with two families that has to be
        // declared.
        if families[0] != families[1] {
            info = info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&families);
        }
        // SAFETY: `info` lives until the call returns.
        let raw =
            unsafe { self.device.create_buffer(&info, None) }.map_err(|e| vk_fault(what, e))?;
        // SAFETY: `raw` is a buffer of this device.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(raw) };
        let allocation = lock(&self.allocator).allocate(&AllocationCreateDesc {
            name: what,
            requirements,
            location: match place {
                Place::Device => MemoryLocation::GpuOnly,
                Place::Shared => MemoryLocation::CpuToGpu,
                Place::Staging => MemoryLocation::GpuToCpu,
            },
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        });
        let allocation = match allocation {
            Ok(allocation) => allocation,
            Err(e) => {
                // SAFETY: the buffer is unused and has no memory.
                unsafe { self.device.destroy_buffer(raw, None) };
                return Err(fault(format!("{what}: cannot allocate {len} bytes: {e}")));
            }
        };
        let mapped = allocation
            .mapped_ptr()
            .map(|p| p.cast::<u8>())
            .filter(|_| place != Place::Device);
        // From here `buf` owns both and frees them when dropped.
        let buf = Buf {
            core: self.clone(),
            raw,
            allocation: Some(allocation),
            len,
            mapped,
        };
        let allocation = buf.allocation.as_ref().expect("just stored");
        // SAFETY: the memory was allocated for this buffer's requirements and is bound once.
        unsafe {
            self.device
                .bind_buffer_memory(raw, allocation.memory(), allocation.offset())
        }
        .map_err(|e| vk_fault(what, e))?;
        if place != Place::Device && mapped.is_none() {
            return Err(fault(format!(
                "{what}: `{}` gave host memory that is not mapped",
                self.name
            )));
        }
        if zeroed {
            match mapped {
                // SAFETY: a new mapping of `len` bytes that nothing else refers to yet.
                Some(ptr) => unsafe { std::ptr::write_bytes(ptr.as_ptr(), 0, len) },
                None => self.one_shot(Which::Compute, |cmd| {
                    // SAFETY: `cmd` is recording; the whole buffer is filled, and its size is
                    // a multiple of 4.
                    unsafe { self.device.cmd_fill_buffer(cmd, raw, 0, vk::WHOLE_SIZE, 0) };
                })?,
            }
        }
        Ok(buf)
    }

    /// Records one command buffer with `record`, submits it and waits for it. For set-up work;
    /// the decode loop has its own command buffer.
    pub(super) fn one_shot(
        &self,
        which: Which,
        record: impl FnOnce(vk::CommandBuffer),
    ) -> Result<()> {
        let device = &self.device;
        let family = match which {
            Which::Compute => self.plan.compute_family,
            Which::Transfer => self.plan.transfer_family,
        };
        // SAFETY: a queue family of this device.
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )
        }
        .map_err(|e| vk_fault("cannot create a command pool", e))?;
        let mut fence = vk::Fence::null();
        let run = || -> std::result::Result<(), vk::Result> {
            // SAFETY: the pool is new and used only here; the command buffer is recorded,
            // submitted and waited for before the pool is destroyed below.
            unsafe {
                let cmd = device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )?[0];
                device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                record(cmd);
                device.end_command_buffer(cmd)?;
                fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
                let cmds = [cmd];
                let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
                {
                    let (queue, _) = self.queue(which);
                    device.queue_submit(*queue, &submit, fence)?;
                }
                device.wait_for_fences(&[fence], true, u64::MAX)
            }
        };
        let result = run();
        // SAFETY: the submission, if there was one, has finished or the device is lost;
        // destroying a null fence is allowed.
        unsafe {
            if result.is_err() {
                // After a failed wait the work may still be running.
                let _ = device.device_wait_idle();
            }
            device.destroy_fence(fence, None);
            device.destroy_command_pool(pool, None);
        }
        result.map_err(|e| vk_fault("a set-up command failed", e))
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        // SAFETY: every object made from the device holds an `Arc<Core>`, so all of them are
        // gone; the allocator is dropped exactly once, here, before the device it frees
        // memory on.
        unsafe {
            let _ = self.device.device_wait_idle();
            ManuallyDrop::drop(&mut *lock(&self.allocator));
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// A buffer on the device.
pub(super) struct Buf {
    core: Arc<Core>,
    pub(super) raw: vk::Buffer,
    allocation: Option<Allocation>,
    len: usize,
    /// Host address, for [`Place::Shared`] and [`Place::Staging`] buffers.
    mapped: Option<NonNull<u8>>,
}

// SAFETY: the handle and the allocation are `Send + Sync` themselves; `mapped` points at the
// allocation's mapping, which lives as long as the buffer and has no thread affinity. The
// backend reads or writes it only while no kernel or copy uses the buffer.
unsafe impl Send for Buf {}
// SAFETY: as above.
unsafe impl Sync for Buf {}

impl Buf {
    /// Host address of the buffer.
    ///
    /// # Panics
    /// If the buffer is device memory.
    pub(super) fn ptr(&self) -> *mut u8 {
        self.mapped
            .expect("a device-memory buffer has no host address")
            .as_ptr()
    }

    /// The first `count` elements as `T`.
    ///
    /// # Safety
    /// Nothing on the device may be writing the buffer, no mutable view of it may be alive,
    /// and `T` must be a type every bit pattern is valid for, of alignment at most 4.
    pub(super) unsafe fn view<T: Copy>(&self, count: usize) -> &[T] {
        assert!(count * size_of::<T>() <= self.len && align_of::<T>() <= 4);
        // SAFETY: in bounds (checked above); buffer memory is aligned to at least 4 bytes
        // (Vulkan aligns storage buffers to their largest scalar); the caller guarantees the
        // rest.
        unsafe { std::slice::from_raw_parts(self.ptr().cast::<T>(), count) }
    }

    /// The first `count` elements as `T`, writable.
    ///
    /// # Safety
    /// As [`view`](Self::view), nothing on the device may be reading the buffer, and no other
    /// view of it may be alive.
    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn view_mut<T: Copy>(&self, count: usize) -> &mut [T] {
        assert!(count * size_of::<T>() <= self.len && align_of::<T>() <= 4);
        // SAFETY: as in `view`; exclusivity is the caller's guarantee.
        unsafe { std::slice::from_raw_parts_mut(self.ptr().cast::<T>(), count) }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        // SAFETY: whoever owned the buffer has waited for every command that used it (the
        // backend waits for each batch; the pool's transfers wait when they are dropped).
        unsafe { self.core.device.destroy_buffer(self.raw, None) };
        if let Some(allocation) = self.allocation.take() {
            // Freeing can fail only for an allocation the allocator does not know.
            let _ = lock(&self.core.allocator).free(allocation);
        }
    }
}

struct Pipeline {
    raw: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
}

/// What one batch is recorded with. Behind a mutex because recording needs exclusive use and
/// the backend's kernels are encoded through `&self`.
struct Recorder {
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// Descriptor sets for the calls of one batch; emptied when the next batch starts.
    sets: vk::DescriptorPool,
    /// Sets the pool was created for.
    max_calls: u32,
}

/// The compiled kernels and the command buffer batches are recorded in.
pub(super) struct Gpu {
    pub(super) core: Arc<Core>,
    pipelines: Vec<Pipeline>,
    recorder: Mutex<Recorder>,
}

impl Gpu {
    /// The kernels on `core`, ready for batches of up to `max_calls` kernel calls.
    pub(super) fn new(core: Arc<Core>, max_calls: u32) -> Result<Gpu> {
        Gpu::with_kernels(core, max_calls, |k| k.spirv)
    }

    /// How many loop rounds one invocation of a kernel gets on this device, if the driver ends
    /// loops early: `shaders/vulkan/loop_selftest.comp` asks for [`LOOP_PROBE`] rounds and
    /// says how many ran. `None`: all of them. (Mesa 22's llvmpipe gives 65,535, counted over
    /// every loop of the invocation together, and the kernel goes on with a wrong result.)
    pub(super) fn loop_budget(&self) -> Result<Option<u32>> {
        let core = &self.core;
        let done = core.alloc(8, Place::Device, true, "loop self-test")?;
        let host = core.alloc(8, Place::Staging, true, "loop self-test")?;
        let pass = self.pass()?;
        pass.run(Kernel::LoopSelftest, &LOOP_PROBE, &[&done], [1, 1, 1])?;
        pass.copy(&done, &host, 8);
        pass.finish()?;
        // SAFETY: the pass has finished, so nothing on the device writes the buffer; this
        // is its only view; every bit pattern is a `u32`.
        let ran = unsafe { host.view::<u32>(2) }[0];
        Ok((ran != LOOP_PROBE).then_some(ran))
    }

    /// As [`new`](Self::new), with each kernel's SPIR-V given by `spirv`. A module the driver
    /// refuses, or a pipeline it cannot build, is [`EngineError::ShaderCompile`].
    pub(super) fn with_kernels(
        core: Arc<Core>,
        max_calls: u32,
        spirv: impl Fn(&KernelDef) -> &[u8],
    ) -> Result<Gpu> {
        // Checked before anything is created on the device.
        let modules = KERNELS
            .iter()
            .map(|k| spirv_words(k.name, spirv(k)))
            .collect::<Result<Vec<_>>>()?;
        // `gpu` owns what has been created so far, so an early return frees it.
        let mut gpu = Gpu {
            core,
            pipelines: Vec::with_capacity(KERNELS.len()),
            recorder: Mutex::new(Recorder {
                cmd_pool: vk::CommandPool::null(),
                cmd: vk::CommandBuffer::null(),
                fence: vk::Fence::null(),
                sets: vk::DescriptorPool::null(),
                max_calls: max_calls.max(1),
            }),
        };
        let device = gpu.core.device.clone();
        for (kernel, words) in KERNELS.iter().zip(&modules) {
            let failed = |e: vk::Result| EngineError::ShaderCompile {
                kernel: kernel.name.to_owned(),
                log: format!("`{}` refused it: {e}", gpu.core.name),
            };
            let bindings: Vec<_> = (0..kernel.buffers as u32)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(kernel.params)];
            // SAFETY: every create-info lives until its call returns. Each object is pushed
            // into `gpu.pipelines` (or destroyed) before the next fallible call, so `Drop`
            // frees it on an early return. The module is destroyed once the pipeline, which
            // keeps its own copy, exists.
            unsafe {
                let set_layout = device
                    .create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                        None,
                    )
                    .map_err(failed)?;
                gpu.pipelines.push(Pipeline {
                    raw: vk::Pipeline::null(),
                    layout: vk::PipelineLayout::null(),
                    set_layout,
                });
                let set_layouts = [set_layout];
                let layout = device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(&set_layouts)
                            .push_constant_ranges(&ranges),
                        None,
                    )
                    .map_err(failed)?;
                gpu.pipelines.last_mut().expect("just pushed").layout = layout;
                let module = device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
                    .map_err(failed)?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let created = device.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)],
                    None,
                );
                device.destroy_shader_module(module, None);
                let raw = created.map_err(|(_, e)| failed(e))?[0];
                gpu.pipelines.last_mut().expect("just pushed").raw = raw;
            }
        }

        let setup = |e: vk::Result| vk_fault("cannot set up the batch recorder", e);
        // SAFETY: as above: each object is stored in the recorder as soon as it exists.
        unsafe {
            let rec = gpu
                .recorder
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner);
            rec.cmd_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(gpu.core.plan.compute_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(setup)?;
            rec.cmd = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(rec.cmd_pool)
                        .command_buffer_count(1),
                )
                .map_err(setup)?[0];
            rec.fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(setup)?;
            let max_calls = rec.max_calls;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(max_calls * MAX_BUFFERS as u32)];
            rec.sets = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(max_calls)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(setup)?;
        }
        // On macOS the standard library's mutex allocates itself the first time it is locked.
        // That happens here, not in the first batch of the decode loop.
        drop(lock(&gpu.recorder));
        Ok(gpu)
    }

    /// Starts a batch of kernel calls. They run in the order they are recorded.
    pub(super) fn pass(&self) -> Result<Pass<'_>> {
        let rec = lock(&self.recorder);
        let device = &self.core.device;
        // SAFETY: the previous batch was waited for, so neither the sets nor the command
        // buffer are in use; the lock gives exclusive use of both.
        unsafe {
            device
                .reset_descriptor_pool(rec.sets, vk::DescriptorPoolResetFlags::empty())
                .and_then(|()| {
                    device.begin_command_buffer(
                        rec.cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                })
        }
        .map_err(|e| vk_fault("cannot start a batch", e))?;
        Ok(Pass {
            gpu: self,
            rec,
            calls: Cell::new(0),
            recording: true,
        })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let device = &self.core.device;
        let rec = self
            .recorder
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        // SAFETY: every batch was waited for; the wait below covers a failed one. Destroying
        // a null handle is allowed, which is what a partly built `Gpu` holds.
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_descriptor_pool(rec.sets, None);
            device.destroy_fence(rec.fence, None);
            device.destroy_command_pool(rec.cmd_pool, None);
            for p in &self.pipelines {
                device.destroy_pipeline(p.raw, None);
                device.destroy_pipeline_layout(p.layout, None);
                device.destroy_descriptor_set_layout(p.set_layout, None);
            }
        }
    }
}

/// One command buffer being recorded.
pub(super) struct Pass<'a> {
    gpu: &'a Gpu,
    rec: MutexGuard<'a, Recorder>,
    /// Kernel calls recorded so far.
    calls: Cell<u32>,
    recording: bool,
}

impl Pass<'_> {
    /// Makes what the commands so far wrote visible to the commands that follow.
    fn barrier(&self) {
        let write = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
        let read = vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ;
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(write)
            .dst_access_mask(read | write)];
        // SAFETY: the command buffer is recording.
        unsafe {
            self.gpu.core.device.cmd_pipeline_barrier(
                self.rec.cmd,
                stages,
                stages,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    /// Records one call of `kernel` with `params` as its push constants and `buffers` at
    /// bindings 0, 1, ..., for `invocations` along x, y and z.
    ///
    /// `P` must be a `repr(C)` struct of 32-bit fields, as the kernel declares it.
    pub(super) fn run<P: Copy>(
        &self,
        kernel: Kernel,
        params: &P,
        buffers: &[&Buf],
        invocations: [usize; 3],
    ) -> Result<()> {
        let core = &self.gpu.core;
        let device = &core.device;
        let def = &KERNELS[kernel as usize];
        let pipeline = &self.gpu.pipelines[kernel as usize];
        assert_eq!(buffers.len(), def.buffers, "{}", def.name);
        assert_eq!(size_of::<P>(), def.params as usize, "{}", def.name);
        let groups = [
            invocations[0].div_ceil(def.local_x as usize),
            invocations[1],
            invocations[2],
        ];
        for (asked, allowed) in groups.iter().zip(core.max_groups) {
            if *asked > allowed as usize {
                return Err(fault(format!(
                    "`{}` over {invocations:?}: `{}` runs at most {:?} work groups at once",
                    def.name, core.name, core.max_groups
                )));
            }
        }

        // Counted here: a driver need not notice that a descriptor pool is overdrawn.
        if self.calls.get() == self.rec.max_calls {
            return Err(fault(format!(
                "the batch has more kernel calls than the {} it was built for",
                self.rec.max_calls
            )));
        }
        self.calls.set(self.calls.get() + 1);

        let mut set = vk::DescriptorSet::null();
        let set_layouts = [pipeline.set_layout];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.rec.sets)
            .set_layouts(&set_layouts);
        // The call is made through the function table because the wrapper returns a `Vec`,
        // which would be an allocation per kernel call in the decode loop.
        // SAFETY: `info` asks for one set, and `set` is room for one.
        unsafe { (device.fp_v1_0().allocate_descriptor_sets)(device.handle(), &info, &mut set) }
            .result()
            .map_err(|e| vk_fault("cannot bind a kernel's buffers", e))?;
        let mut infos = [vk::DescriptorBufferInfo::default(); MAX_BUFFERS];
        for (info, buffer) in infos.iter_mut().zip(buffers) {
            *info = info.buffer(buffer.raw).range(vk::WHOLE_SIZE);
        }
        let mut writes = [vk::WriteDescriptorSet::default(); MAX_BUFFERS];
        for (i, write) in writes.iter_mut().enumerate().take(buffers.len()) {
            *write = write
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&infos[i]));
        }
        // SAFETY: `params` is a live value of `size_of::<P>()` bytes without padding (see the
        // function's contract).
        let bytes = unsafe {
            std::slice::from_raw_parts((params as *const P).cast::<u8>(), size_of::<P>())
        };
        // SAFETY: the command buffer is recording and the lock gives exclusive use of it; the
        // set was just allocated and is not in use; the buffers outlive the batch, which the
        // backend waits for before it returns.
        unsafe {
            device.update_descriptor_sets(&writes[..buffers.len()], &[]);
            let cmd = self.rec.cmd;
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline.raw);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &[set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                pipeline.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes,
            );
            device.cmd_dispatch(cmd, groups[0] as u32, groups[1] as u32, groups[2] as u32);
        }
        self.barrier();
        Ok(())
    }

    /// Records a copy of the first `len` bytes of `src` to the start of `dst`.
    pub(super) fn copy(&self, src: &Buf, dst: &Buf, len: usize) {
        assert!(len <= src.len && len <= dst.len);
        if len == 0 {
            return;
        }
        let region = [vk::BufferCopy::default().size(len as u64)];
        // SAFETY: the command buffer is recording; the range is inside both buffers, which
        // are different buffers.
        unsafe {
            self.gpu
                .core
                .device
                .cmd_copy_buffer(self.rec.cmd, src.raw, dst.raw, &region);
        }
        self.barrier();
    }

    /// Submits the calls and waits for them.
    pub(super) fn finish(mut self) -> Result<()> {
        let core = &self.gpu.core;
        let device = &core.device;
        self.recording = false;
        let cmds = [self.rec.cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        // SAFETY: the command buffer was recorded by this pass and is submitted once; the
        // fence is unsignalled (it is reset after every wait) and the queue is locked for
        // the submission.
        unsafe {
            device.end_command_buffer(self.rec.cmd).and_then(|()| {
                let queue = lock(&core.compute_queue);
                device.queue_submit(*queue, &submit, self.rec.fence)
            })
        }
        .map_err(|e| vk_fault("cannot submit a batch", e))?;
        // SAFETY: the fence belongs to this device and was just submitted with.
        unsafe {
            device
                .wait_for_fences(&[self.rec.fence], true, u64::MAX)
                .and_then(|()| device.reset_fences(&[self.rec.fence]))
        }
        .map_err(|e| vk_fault("the device failed while running a batch", e))
    }
}

impl Drop for Pass<'_> {
    fn drop(&mut self) {
        if self.recording {
            // A batch abandoned half-recorded: the command buffer has to leave the recording
            // state before the next batch can begin it.
            // SAFETY: the command buffer is recording and was never submitted.
            let _ = unsafe { self.gpu.core.device.end_command_buffer(self.rec.cmd) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16::{f16_to_f32, f32_to_f16};

    const G: vk::QueueFlags = vk::QueueFlags::GRAPHICS;
    const C: vk::QueueFlags = vk::QueueFlags::COMPUTE;
    const T: vk::QueueFlags = vk::QueueFlags::TRANSFER;

    fn flags(bits: &[vk::QueueFlags]) -> vk::QueueFlags {
        bits.iter().fold(vk::QueueFlags::empty(), |a, b| a | *b)
    }

    /// No machine this is developed on has a transfer-only queue, so the choice is tested on
    /// the queue families real devices report.
    #[test]
    fn queues_are_chosen_from_what_the_device_offers() {
        let sparse = vk::QueueFlags::SPARSE_BINDING;
        // A discrete GPU: everything, transfer only, compute without graphics.
        let discrete = [
            (flags(&[G, C, T, sparse]), 16),
            (flags(&[T, sparse]), 2),
            (flags(&[C, T, sparse]), 8),
        ];
        assert_eq!(
            choose_queues(&discrete),
            Some(QueuePlan {
                compute_family: 2,
                transfer_family: 1,
                transfer_index: 0,
                transfer: TransferQueue::Dedicated,
            })
        );
        // An integrated GPU with one family of several queues.
        assert_eq!(
            choose_queues(&[(flags(&[G, C, T]), 4)]),
            Some(QueuePlan {
                compute_family: 0,
                transfer_family: 0,
                transfer_index: 1,
                transfer: TransferQueue::Separate,
            })
        );
        // Several identical families of one queue each.
        assert_eq!(
            choose_queues(&[(flags(&[G, C, T]), 1), (flags(&[G, C, T]), 1)]),
            Some(QueuePlan {
                compute_family: 0,
                transfer_family: 1,
                transfer_index: 0,
                transfer: TransferQueue::Separate,
            })
        );
        // A software implementation: one queue.
        assert_eq!(
            choose_queues(&[(flags(&[G, C, T]), 1)]),
            Some(QueuePlan {
                compute_family: 0,
                transfer_family: 0,
                transfer_index: 0,
                transfer: TransferQueue::Shared,
            })
        );
        // A transfer-only family is preferred to a second general one, wherever it is listed;
        // a family with no queues, or that only decodes video, is not a candidate.
        let video = vk::QueueFlags::VIDEO_DECODE_KHR;
        assert_eq!(
            choose_queues(&[
                (video, 1),
                (flags(&[G, C, T]), 1),
                (flags(&[C, T]), 0),
                (flags(&[G, T]), 1),
                (T, 1),
            ]),
            Some(QueuePlan {
                compute_family: 1,
                transfer_family: 4,
                transfer_index: 0,
                transfer: TransferQueue::Dedicated,
            })
        );
        // Nothing computes.
        assert_eq!(choose_queues(&[(flags(&[G, T]), 1), (T, 2)]), None);
        assert_eq!(choose_queues(&[]), None);
    }

    #[test]
    fn the_shipped_kernels_are_spirv_and_what_is_not_is_a_compile_error() {
        for kernel in &KERNELS {
            let words = spirv_words(kernel.name, kernel.spirv).unwrap();
            assert!(words.len() > 100, "{}", kernel.name);
        }
        let good = KERNELS[0].spirv;
        let mut wrong_magic = good.to_vec();
        wrong_magic[0] ^= 0xFF;
        let mut too_new = good.to_vec();
        too_new[5] = 7;
        for (bytes, needle) in [
            (&b"#version 450\nvoid main() {}\n"[..], "magic number"),
            (&good[..good.len() - 2], "not a SPIR-V module"),
            (&good[..8], "not a SPIR-V module"),
            (&wrong_magic[..], "magic number"),
            (&too_new[..], "SPIR-V 1.7"),
        ] {
            match spirv_words("rope_inplace", bytes).unwrap_err() {
                EngineError::ShaderCompile { kernel, log } => {
                    assert_eq!(kernel, "rope_inplace");
                    assert!(log.contains(needle), "`{needle}` not in `{log}`");
                }
                other => panic!("{other}"),
            }
        }
    }

    /// The tests below need a Vulkan device and are run with `--ignored` where there is one.
    fn core() -> Arc<Core> {
        let core = Core::open().expect("a Vulkan 1.3 device");
        println!(
            "device `{}`, software: {}, transfer queue: {:?}",
            core.name(),
            core.is_software(),
            core.plan.transfer
        );
        core
    }

    #[test]
    #[ignore = "needs a Vulkan device"]
    fn device_a_kernel_that_is_not_spirv_is_refused_before_the_driver_sees_it() {
        let err = Gpu::with_kernels(core(), 4, |k| {
            if k.name == "swiglu" {
                b"not a kernel, twenty bytes long!"
            } else {
                k.spirv
            }
        })
        .err()
        .expect("must fail");
        match err {
            EngineError::ShaderCompile { kernel, log } => {
                assert_eq!(kernel, "swiglu");
                assert!(log.contains("magic number"), "{log}");
            }
            other => panic!("{other}"),
        }
    }

    #[test]
    #[ignore = "needs a Vulkan device"]
    fn device_buffers_are_zeroed_and_limits_are_enforced() {
        let core = core();
        let gpu = Gpu::new(core.clone(), 2).unwrap();
        let device = core.alloc(4096, Place::Device, true, "test").unwrap();
        let host = core.alloc(4096, Place::Staging, false, "test").unwrap();
        // SAFETY: nothing else uses the new buffer.
        unsafe { host.view_mut::<u32>(1024) }.fill(0xDEAD_BEEF);
        let pass = gpu.pass().unwrap();
        pass.copy(&device, &host, 4096);
        pass.finish().unwrap();
        // SAFETY: the pass has finished.
        assert!(unsafe { host.view::<u32>(1024) }.iter().all(|&w| w == 0));

        let err = core
            .alloc(
                core.max_range as usize + 4,
                Place::Device,
                false,
                "too large",
            )
            .err()
            .expect("refused");
        assert!(err.to_string().contains("too large"), "{err}");

        // More kernel calls than the recorder was built for, and more work groups than the
        // device runs, are errors; the recorder works afterwards.
        let a = core.alloc(1024, Place::Shared, true, "test").unwrap();
        let b = core.alloc(1024, Place::Shared, true, "test").unwrap();
        let pass = gpu.pass().unwrap();
        let params = [16u32, 1];
        pass.run(Kernel::Swiglu, &params, &[&a, &b], [16, 1, 1])
            .unwrap();
        pass.run(Kernel::Swiglu, &params, &[&a, &b], [16, 1, 1])
            .unwrap();
        let err = pass
            .run(Kernel::Swiglu, &params, &[&a, &b], [16, 1, 1])
            .unwrap_err();
        assert!(err.to_string().contains("more kernel calls"), "{err}");
        let too_many = core.max_groups[1] as usize + 1;
        let err = pass
            .run(Kernel::Swiglu, &params, &[&a, &b], [16, too_many, 1])
            .unwrap_err();
        assert!(err.to_string().contains("work groups"), "{err}");
        drop(pass);
        let pass = gpu.pass().unwrap();
        pass.run(Kernel::Swiglu, &params, &[&a, &b], [16, 1, 1])
            .unwrap();
        pass.finish().unwrap();
    }

    /// The device either runs a long loop whole or says how far it got, and what it says is
    /// the same twice.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn the_loop_budget_of_the_device_is_measured() {
        let core = core();
        let gpu = Gpu::new(core.clone(), 2).unwrap();
        let budget = gpu.loop_budget().unwrap();
        assert_eq!(budget, gpu.loop_budget().unwrap());
        match budget {
            None => println!("`{}` runs a loop of {LOOP_PROBE} rounds whole", core.name()),
            Some(rounds) => {
                assert!(rounds < LOOP_PROBE);
                println!(
                    "`{}` ends an invocation's loops after {rounds} rounds",
                    core.name()
                );
            }
        }
    }

    /// The kernels convert half floats in integer arithmetic. This checks that on the device:
    /// every half to its float exactly, and floats to the nearest half, ties to even, as the
    /// host does.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn device_half_floats_convert_as_they_do_on_the_host() {
        let core = core();
        let gpu = Gpu::new(core.clone(), 2).unwrap();
        // Every half as a float, the float just below and above it, and the midpoints
        // between neighbouring halves (the ties), then a sweep of other floats.
        let mut values: Vec<u32> = Vec::new();
        for h in 0..=u16::MAX {
            let f = f16_to_f32(h);
            let bits = f.to_bits();
            values.extend([bits, bits.wrapping_sub(1), bits.wrapping_add(1)]);
            let next = f16_to_f32(h.wrapping_add(1));
            if f.is_finite() && next.is_finite() {
                values.push((((f64::from(f) + f64::from(next)) / 2.0) as f32).to_bits());
            }
        }
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..65_536 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            values.push((state >> 32) as u32);
        }
        let count = values.len();
        let input = core.alloc(count * 4, Place::Shared, false, "test").unwrap();
        let exact = core.alloc(65_536 * 4, Place::Device, true, "test").unwrap();
        let halves = core.alloc(count * 4, Place::Device, true, "test").unwrap();
        let exact_host = core
            .alloc(65_536 * 4, Place::Staging, true, "test")
            .unwrap();
        let halves_host = core.alloc(count * 4, Place::Staging, true, "test").unwrap();
        // SAFETY: nothing else uses the new buffer.
        unsafe { input.view_mut::<u32>(count) }.copy_from_slice(&values);
        let pass = gpu.pass().unwrap();
        pass.run(
            Kernel::HalfSelftest,
            &(count as u32),
            &[&input, &exact, &halves],
            [count.max(65_536), 1, 1],
        )
        .unwrap();
        pass.copy(&exact, &exact_host, 65_536 * 4);
        pass.copy(&halves, &halves_host, count * 4);
        pass.finish().unwrap();

        // SAFETY: the pass has finished; nothing else views the buffers.
        let (exact, halves) = unsafe {
            (
                exact_host.view::<u32>(65_536),
                halves_host.view::<u32>(count),
            )
        };
        for h in 0..=u16::MAX {
            let (got, want) = (exact[h as usize], f16_to_f32(h).to_bits());
            let both_nan = f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan();
            assert!(
                got == want || both_nan,
                "half {h:#06x}: {got:#010x}, want {want:#010x}"
            );
        }
        for (i, &bits) in values.iter().enumerate() {
            let (got, want) = (halves[i] as u16, f32_to_f16(f32::from_bits(bits)));
            let nan = |h: u16| h & 0x7C00 == 0x7C00 && h & 0x03FF != 0;
            assert!(
                (got == want || (nan(got) && nan(want))) && halves[i] <= 0xFFFF,
                "float {bits:#010x}: half {:#06x}, want {want:#06x}",
                halves[i]
            );
        }
        println!(
            "{count} floats and 65536 halves convert on `{}` as on the host",
            core.name()
        );
    }
}
