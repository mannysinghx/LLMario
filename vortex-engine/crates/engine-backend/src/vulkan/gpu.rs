//! The Vulkan objects the backend uses: the device and its queues, the kernels, buffers, and
//! one command buffer per batch.

use super::NAME;
use crate::f16::first_wrong_half;
use ash::vk;
use ash::vk::Handle;
use engine_core::{EngineError, Result};
use gpu_allocator::vulkan::{
    Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc,
};
use gpu_allocator::{AllocationSizes, AllocatorDebugSettings, MemoryLocation};
use std::cell::{Cell, RefCell};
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
    AttentionCombine,
    Swiglu,
    /// Run once when the kernels are built: see [`Gpu::native_halves`].
    HalfSelftest,
    GemvF32,
    GemvF16,
    GemvBf16,
    GemvQ4_0,
    GemvQ5_0,
    GemvQ8_0,
    GemvQ4K,
    GemvQ6K,
    GemmF32,
    GemmF16,
    GemmBf16,
    GemmQ4_0,
    GemmQ5_0,
    GemmQ8_0,
    GemmQ4K,
    GemmQ6K,
    /// Run once when a backend starts: see [`Gpu::loop_budget`].
    LoopSelftest,
    /// Run once when the kernels are built: see [`Gpu::fused_fma`].
    FmaSelftest,
}

/// How many invocations a kernel's work groups have (along x; y and z are 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Local {
    /// As many as the kernel's source says (`local_size_x`).
    Fixed(u32),
    /// As many as the backend chooses when the kernel is built, through the kernel's
    /// specialization constant 0: [`Threads::matrix`], [`Threads::norm`] or
    /// [`Threads::combine`].
    Matrix,
    Norm,
    Combine,
}

/// The work-group sizes the backend chooses when it builds the kernels. Each is a multiple of
/// 32 and at most [`MOST_THREADS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Threads {
    /// `fused_dequant_gemv_*`: as many as the device allows.
    pub(super) matrix: u32,
    /// `fused_rmsnorm_residual`: as many as the device allows.
    pub(super) norm: u32,
    /// `paged_attention_combine`: one for each element of an attention head.
    pub(super) combine: u32,
}

/// The largest work group the kernels are written for (the size of what they keep in shared
/// memory for each invocation).
pub(super) const MOST_THREADS: u32 = 1024;

/// What the kernels need of a device, both of which Vulkan requires of every device: work
/// groups of this many invocations (`fused_dequant_gemm_*`) and this much shared memory
/// (`fused_dequant_gemv_*`).
const NEEDS_THREADS: u32 = 128;
const NEEDS_SHARED_BYTES: u32 = 16_384;

/// The work groups of one kernel call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Grid {
    /// One invocation for each point of this grid: work groups enough to cover it along x.
    Threads([usize; 3]),
    /// This many work groups.
    Groups([usize; 3]),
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
    /// Invocations per work group.
    local: Local,
}

macro_rules! kernel {
    ($name:literal, $buffers:literal, $params:literal, $local:expr) => {
        KernelDef {
            name: $name,
            spirv: include_bytes!(concat!("../../../../shaders/vulkan/spv/", $name, ".spv")),
            buffers: $buffers,
            params: $params,
            local: $local,
        }
    };
}

pub(super) const KERNELS: [KernelDef; 25] = [
    kernel!("fused_rmsnorm_residual", 4, 24, Local::Norm),
    kernel!("rope_inplace", 3, 16, Local::Fixed(16)),
    kernel!("kv_store", 4, 32, Local::Fixed(64)),
    kernel!("paged_attention_v2", 6, 52, Local::Fixed(32)),
    kernel!("paged_attention_combine", 3, 52, Local::Combine),
    kernel!("swiglu", 2, 8, Local::Fixed(64)),
    kernel!("half_selftest", 4, 4, Local::Fixed(64)),
    kernel!("fused_dequant_gemv_f32", 4, 28, Local::Matrix),
    kernel!("fused_dequant_gemv_f16", 4, 28, Local::Matrix),
    kernel!("fused_dequant_gemv_bf16", 4, 28, Local::Matrix),
    kernel!("fused_dequant_gemv_q4_0", 4, 28, Local::Matrix),
    kernel!("fused_dequant_gemv_q5_0", 4, 28, Local::Matrix),
    kernel!("fused_dequant_gemv_q8_0", 4, 28, Local::Matrix),
    kernel!("fused_dequant_gemv_q4_k", 4, 28, Local::Matrix),
    kernel!("fused_dequant_gemv_q6_k", 4, 28, Local::Matrix),
    kernel!("fused_dequant_gemm_f32", 4, 28, Local::Fixed(128)),
    kernel!("fused_dequant_gemm_f16", 4, 28, Local::Fixed(128)),
    kernel!("fused_dequant_gemm_bf16", 4, 28, Local::Fixed(128)),
    kernel!("fused_dequant_gemm_q4_0", 4, 28, Local::Fixed(128)),
    kernel!("fused_dequant_gemm_q5_0", 4, 28, Local::Fixed(128)),
    kernel!("fused_dequant_gemm_q8_0", 4, 28, Local::Fixed(128)),
    kernel!("fused_dequant_gemm_q4_k", 4, 28, Local::Fixed(128)),
    kernel!("fused_dequant_gemm_q6_k", 4, 28, Local::Fixed(128)),
    kernel!("loop_selftest", 1, 4, Local::Fixed(1)),
    kernel!("fma_selftest", 3, 4, Local::Fixed(64)),
];

/// Cases of the fused multiply-add self-test: a multiple of 4.
const FMA_CASES: usize = 4096;

/// The cases of the fused multiply-add self-test: `a`, `b` and `c` for each, finite and far
/// from overflow. In the first, and in every second one after it, `c` cancels the rounded
/// product, so that what is left is the product's rounding error, which only a fused
/// multiply-add keeps.
fn fma_cases() -> Vec<f32> {
    /// A float of any sign and mantissa, between 2^-8 and 2^8 in size.
    fn float(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (*state >> 32) as u32;
        let exponent = 127 - 8 + (bits >> 23) % 16;
        f32::from_bits((bits & 0x807F_FFFF) | (exponent << 23))
    }
    // (1 + 2^-12)^2 is 1 + 2^-11 + 2^-24, half way between two floats: rounded, 1 + 2^-11.
    let tie = 1.0 + 2f32.powi(-12);
    let mut cases = vec![tie, tie, -(1.0 + 2f32.powi(-11))];
    let mut state = 0x243F_6A88_85A3_08D3u64;
    while cases.len() < 3 * FMA_CASES {
        let (a, b) = (float(&mut state), float(&mut state));
        let c = if (cases.len() / 3) % 2 == 1 {
            -(a * b)
        } else {
            float(&mut state)
        };
        cases.extend([a, b, c]);
    }
    cases
}

/// The first of `cases` (see [`fma_cases`]) whose result in `results` (the bits of a float
/// for each case) is not the fused multiply-add of its three numbers: the case, what the
/// result is, and what it should be.
fn first_unfused(cases: &[f32], results: &[u32]) -> Option<(usize, f32, f32)> {
    cases
        .chunks_exact(3)
        .zip(results)
        .enumerate()
        .find_map(|(i, (case, &bits))| {
            let want = case[0].mul_add(case[1], case[2]);
            (bits != want.to_bits()).then_some((i, f32::from_bits(bits), want))
        })
}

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

/// Which of a kernel's `buffers` storage buffers it may write: bit `b` for binding `b`. A
/// binding counts as read only if the module says so, with `NonWritable` on every variable
/// at that binding or on every member of its block. Anything this does not recognise may be
/// written: a binding no variable names, and every binding of a module that declares
/// buffers or decorations in a way not read here (decoration groups, the `BufferBlock` of
/// SPIR-V before 1.3, untyped variables). In a module without those, a buffer bound past
/// `buffers`, or with no binding, is an error: the backend would bind nothing there.
///
/// The backend records a memory barrier before a kernel that writes a buffer in use, or
/// reads one that was written (see [`Uses`]), so this is read from the module that is run and
/// not from a table beside it.
fn written_bindings(kernel: &str, words: &[u32], buffers: usize) -> Result<u32> {
    // The opcodes, decorations and storage class read here, as SPIR-V 1.6 numbers them.
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_GROUP_DECORATE: u32 = 74;
    const OP_GROUP_MEMBER_DECORATE: u32 = 75;
    const OP_UNTYPED_VARIABLE: u32 = 4418;
    const BUFFER_BLOCK: u32 = 3;
    const NON_WRITABLE: u32 = 24;
    const BINDING: u32 = 33;
    const STORAGE_BUFFER: u32 = 12;
    let bad = |log: String| EngineError::ShaderCompile {
        kernel: kernel.to_owned(),
        log,
    };
    // Ids to what the module says of them.
    let mut bindings: Vec<(u32, u32)> = Vec::new();
    let mut read_only_ids: Vec<u32> = Vec::new();
    let mut read_only_members: Vec<(u32, u32)> = Vec::new();
    let mut struct_members: Vec<(u32, u32)> = Vec::new();
    let mut pointers: Vec<(u32, u32)> = Vec::new();
    let mut arrays: Vec<(u32, u32)> = Vec::new();
    let mut variables: Vec<(u32, u32)> = Vec::new();
    // The module says what it binds in a way that is not read below.
    let mut unread = false;
    let mut at = 5;
    while at < words.len() {
        let (count, op) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
        if count == 0 || at + count > words.len() {
            return Err(bad(format!("word {at} is not the start of an instruction")));
        }
        let w = &words[at..at + count];
        match (op, count) {
            (OP_DECORATE, 4) if w[2] == BINDING => bindings.push((w[1], w[3])),
            (OP_DECORATE, 3) if w[2] == NON_WRITABLE => read_only_ids.push(w[1]),
            (OP_DECORATE, 3) if w[2] == BUFFER_BLOCK => unread = true,
            (OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE | OP_UNTYPED_VARIABLE, _) => {
                unread = true;
            }
            (OP_MEMBER_DECORATE, 4) if w[3] == NON_WRITABLE => {
                read_only_members.push((w[1], w[2]));
            }
            (OP_TYPE_STRUCT, 2..) => struct_members.push((w[1], count as u32 - 2)),
            (OP_TYPE_POINTER, 4) => pointers.push((w[1], w[3])),
            (OP_TYPE_ARRAY, 4) | (OP_TYPE_RUNTIME_ARRAY, 3) => arrays.push((w[1], w[2])),
            (OP_VARIABLE, 4..) if w[3] == STORAGE_BUFFER => variables.push((w[2], w[1])),
            _ => {}
        }
        at += count;
    }
    let find = |pairs: &[(u32, u32)], id: u32| pairs.iter().find(|p| p.0 == id).map(|p| p.1);
    let all = if buffers >= 32 {
        u32::MAX
    } else {
        (1u32 << buffers) - 1
    };
    if unread {
        return Ok(all);
    }
    let (mut read_only, mut written) = (0u32, 0u32);
    for &(variable, pointer) in &variables {
        let Some(binding) = find(&bindings, variable) else {
            return Err(bad("it has a storage buffer without a binding".to_owned()));
        };
        if binding as usize >= buffers {
            return Err(bad(format!(
                "it binds a buffer at {binding}; the backend gives it {buffers} buffers"
            )));
        }
        // The variable's block: through its pointer, and through arrays of blocks (which
        // are no deeper than the module has array types).
        let mut block = find(&pointers, pointer);
        for _ in 0..=arrays.len() {
            let Some(element) = block.and_then(|id| find(&arrays, id)) else {
                break;
            };
            block = Some(element);
        }
        if block.is_some_and(|id| find(&arrays, id).is_some()) {
            return Err(bad("an array type contains itself".to_owned()));
        }
        let members = block.and_then(|id| find(&struct_members, id).map(|n| (id, n)));
        let sealed = read_only_ids.contains(&variable)
            || members.is_some_and(|(id, n)| {
                n > 0 && (0..n).all(|m| read_only_members.contains(&(id, m)))
            });
        if sealed {
            read_only |= 1 << binding;
        } else {
            written |= 1 << binding;
        }
    }
    // A binding no variable was found for may be written, as may one any variable writes.
    Ok(all & (written | !read_only))
}

/// Buffers a batch keeps note of between two memory barriers. A command that would make
/// them more is given a barrier first.
const TRACKED: usize = 16;
const _: () = assert!(TRACKED >= MAX_BUFFERS && TRACKED >= 2);

/// The buffers the commands of a batch have used since its last memory barrier, and whether
/// one of them may have written each.
///
/// Vulkan orders two commands of a command buffer that use the same memory only if a
/// barrier lies between them, and needs the order unless both only read: a barrier belongs
/// before a command that writes a buffer in this list, or reads one that was written. A
/// barrier orders everything before it against everything after it, so the list is emptied
/// at each one.
#[derive(Clone, Copy)]
struct Uses {
    buffers: [(vk::Buffer, bool); TRACKED],
    count: usize,
}

impl Uses {
    const NONE: Uses = Uses {
        buffers: [(vk::Buffer::null(), false); TRACKED],
        count: 0,
    };

    /// Whether a barrier must be recorded before a command that uses `buffers`, each with
    /// whether the command may write it: one of them conflicts with a use in the list, or
    /// the list has no room for them all. Decided before anything is noted, so a barrier
    /// that is recorded never loses the uses of the command it stands before.
    fn needs_barrier(&self, buffers: &[(vk::Buffer, bool)]) -> bool {
        let listed = &self.buffers[..self.count];
        let conflict = buffers.iter().any(|&(buffer, writes)| {
            listed
                .iter()
                .any(|&(used, written)| used == buffer && (writes || written))
        });
        // A buffer the command names twice is counted twice: never too little room.
        conflict || self.count + buffers.len() > TRACKED
    }

    /// Forgets every use: a barrier was recorded.
    fn clear(&mut self) {
        self.count = 0;
    }

    /// Notes the uses of a command that was recorded.
    fn note(&mut self, buffers: &[(vk::Buffer, bool)]) {
        for &(buffer, writes) in buffers {
            match self.buffers[..self.count]
                .iter_mut()
                .find(|(used, _)| *used == buffer)
            {
                Some((_, written)) => *written |= writes,
                None => {
                    self.buffers[self.count] = (buffer, writes);
                    self.count += 1;
                }
            }
        }
    }
}

/// One command of a batch as the device was given it, kept for the tests while
/// [`Gpu::trace`] is on: a kernel call or a copy with its buffers by handle, or a memory
/// barrier with its masks. The commands of a batch are in the order they were recorded in;
/// a batch that was finished begins and ends with a barrier.
///
/// The entry of a barrier is made where the barrier is recorded, from the masks it is
/// recorded with, and the entry of a command right after the command. That the two calls
/// reach the driver as they are written is what this cannot show.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Recorded {
    /// Counts the batches of this backend's device, self-tests included.
    pub pass: u64,
    /// The kernel's name, `copy` or `barrier`.
    pub name: &'static str,
    /// Buffers the command reads and does not write.
    pub reads: Vec<u64>,
    /// Buffers the command may write (and may read).
    pub writes: Vec<u64>,
    /// A barrier's source stages, source accesses, destination stages and destination
    /// accesses, as Vulkan numbers them.
    pub barrier: Option<[u32; 4]>,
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
    pub(super) max_groups: [u32; 3],
    /// Most invocations of one work group that is one invocation deep and high
    /// (`maxComputeWorkGroupInvocations` and `maxComputeWorkGroupSize[0]`).
    max_local: u32,
    /// Bytes of shared memory a work group has (`maxComputeSharedMemorySize`).
    max_shared: u32,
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
            max_local: limits
                .max_compute_work_group_invocations
                .min(limits.max_compute_work_group_size[0]),
            max_shared: limits.max_compute_shared_memory_size,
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

    /// The largest work group to build a kernel with on this device, if no more than `most`
    /// are wanted: whole 32s, at most [`MOST_THREADS`], and at least one 32.
    pub(super) fn most_threads(&self, most: u32) -> u32 {
        (self.max_local.min(MOST_THREADS).min(most) / 32).max(1) * 32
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
    /// Invocations of one of the kernel's work groups.
    local_x: u32,
    /// The bindings the kernel may write: see [`written_bindings`].
    writes: u32,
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
    /// Batches begun.
    passes: u64,
    /// The commands of the batches since [`Gpu::trace`] asked for them, if it did.
    trace: Option<Vec<Recorded>>,
}

/// The compiled kernels and the command buffer batches are recorded in.
pub(super) struct Gpu {
    pub(super) core: Arc<Core>,
    /// One for each of [`KERNELS`], in their order.
    pipelines: Vec<Pipeline>,
    recorder: Mutex<Recorder>,
    /// Whether the kernels were built to leave half floats to the device: see
    /// [`Gpu::native_halves`].
    native_half: bool,
    /// Whether the matrix kernels were built to sum with fused multiply-adds: see
    /// [`Gpu::fused_fma`].
    fused: bool,
}

impl Gpu {
    /// The kernels on `core`, with work groups of `threads`, ready for batches of up to
    /// `max_calls` kernel calls.
    pub(super) fn new(core: Arc<Core>, max_calls: u32, threads: Threads) -> Result<Gpu> {
        Gpu::with_kernels(core, max_calls, threads, |k| k.spirv)
    }

    /// Whether the kernels leave half floats to the device.
    pub(super) fn native_half(&self) -> bool {
        self.native_half
    }

    /// Whether the matrix kernels sum with fused multiply-adds.
    pub(super) fn fused(&self) -> bool {
        self.fused
    }

    /// Whether the device's `fma()` is a fused multiply-add, one correctly rounded operation,
    /// on floats and on vectors of them: `shaders/vulkan/fma_selftest.comp` computes
    /// [`FMA_CASES`] cases both ways. Vulkan lets a device compute it as a product and a sum.
    /// If it is fused, the matrix kernels are built to sum with it; if not, which is logged
    /// as a warning, to round every product and every sum, which a driver may not fuse
    /// either. So the two families of matrix kernels agree bit for bit on every device; which
    /// bits they agree on depends on the device.
    fn fused_fma(&self) -> Result<bool> {
        Ok(match self.fma_selftest()? {
            None => true,
            Some((form, [a, b, c], got, want)) => {
                tracing::warn!(
                    device = self.core.name(),
                    "the Vulkan device's fma() on {form} gives {got:e} for {a:e} * {b:e} + \
                     {c:e}, not the fused {want:e}: the matrix kernels round every product \
                     and every sum, which is slower on some drivers"
                );
                false
            }
        })
    }

    /// Runs `fma_selftest.comp`. The first case the device's `fma()` does not compute as a
    /// fused multiply-add, if there is one: on floats or on vectors, the case's three
    /// numbers, what the device made of them, and what they make.
    #[allow(clippy::type_complexity)]
    fn fma_selftest(&self) -> Result<Option<(&'static str, [f32; 3], f32, f32)>> {
        let core = &self.core;
        let what = "fma self-test";
        let cases = fma_cases();
        let input = core.alloc(cases.len() * 4, Place::Shared, false, what)?;
        let scalar = core.alloc(FMA_CASES * 4, Place::Device, false, what)?;
        let vector = core.alloc(FMA_CASES * 4, Place::Device, false, what)?;
        let scalar_host = core.alloc(FMA_CASES * 4, Place::Staging, true, what)?;
        let vector_host = core.alloc(FMA_CASES * 4, Place::Staging, true, what)?;
        // SAFETY: nothing else uses the new buffer.
        unsafe { input.view_mut::<f32>(cases.len()) }.copy_from_slice(&cases);
        let pass = self.pass()?;
        pass.run(
            Kernel::FmaSelftest,
            &((FMA_CASES / 4) as u32),
            &[&input, &scalar, &vector],
            Grid::Threads([FMA_CASES / 4, 1, 1]),
        )?;
        pass.copy(&scalar, &scalar_host, FMA_CASES * 4);
        pass.copy(&vector, &vector_host, FMA_CASES * 4);
        pass.finish()?;
        // SAFETY: the pass has finished, so nothing on the device writes the buffers; these
        // are their only views; every bit pattern is a `u32`.
        let (scalar, vector) = unsafe {
            (
                scalar_host.view::<u32>(FMA_CASES),
                vector_host.view::<u32>(FMA_CASES),
            )
        };
        let wrong = first_unfused(&cases, scalar)
            .map(|wrong| ("floats", wrong))
            .or_else(|| first_unfused(&cases, vector).map(|wrong| ("vectors", wrong)));
        Ok(wrong.map(|(form, (case, got, want))| {
            let numbers = [cases[3 * case], cases[3 * case + 1], cases[3 * case + 2]];
            (form, numbers, got, want)
        }))
    }

    /// Whether the device's own conversion of half floats (`unpackHalf2x16`) gives the exact
    /// float for every one of the 65,536 halves: `shaders/vulkan/half_selftest.comp` converts
    /// them all. If it does, the kernels are built to use it; if not, which is logged as a
    /// warning, to convert in integer arithmetic, which is slower and gives the same floats.
    fn native_halves(&self) -> Result<bool> {
        const HALVES: usize = 1 << 16;
        let core = &self.core;
        let what = "half self-test";
        let none = core.alloc(16, Place::Device, true, what)?;
        let exact = core.alloc(HALVES * 4, Place::Device, false, what)?;
        let native = core.alloc(HALVES * 4, Place::Device, false, what)?;
        let host = core.alloc(HALVES * 4, Place::Staging, true, what)?;
        let pass = self.pass()?;
        // No floats to convert the other way.
        pass.run(
            Kernel::HalfSelftest,
            &0u32,
            &[&none, &exact, &none, &native],
            Grid::Threads([HALVES, 1, 1]),
        )?;
        pass.copy(&native, &host, HALVES * 4);
        pass.finish()?;
        // SAFETY: the pass has finished, so nothing on the device writes the buffer; this
        // is its only view; every bit pattern is a `u32`.
        let floats = unsafe { host.view::<u32>(HALVES) };
        Ok(match first_wrong_half(floats) {
            None => true,
            Some((half, got, want)) => {
                tracing::warn!(
                    device = core.name(),
                    "the Vulkan device converts the half float {half:#06x} to {got:e}, not \
                     {want:e}: the kernels convert half floats in integer arithmetic, which \
                     is slower"
                );
                false
            }
        })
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
        pass.run(
            Kernel::LoopSelftest,
            &LOOP_PROBE,
            &[&done],
            Grid::Groups([1, 1, 1]),
        )?;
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
        threads: Threads,
        spirv: impl Fn(&KernelDef) -> &[u8],
    ) -> Result<Gpu> {
        // Checked before anything is created on the device.
        let modules = KERNELS
            .iter()
            .map(|k| spirv_words(k.name, spirv(k)))
            .collect::<Result<Vec<_>>>()?;
        if core.max_local < NEEDS_THREADS || core.max_shared < NEEDS_SHARED_BYTES {
            return Err(EngineError::Unsupported(format!(
                "`{}` runs work groups of {} invocations with {} bytes of shared memory; the \
                 kernels need {NEEDS_THREADS} and {NEEDS_SHARED_BYTES}",
                core.name, core.max_local, core.max_shared
            )));
        }
        let local_x: Vec<u32> = KERNELS
            .iter()
            .map(|k| match k.local {
                Local::Fixed(n) => n,
                Local::Matrix => threads.matrix,
                Local::Norm => threads.norm,
                Local::Combine => threads.combine,
            })
            .collect();
        for (kernel, &n) in KERNELS.iter().zip(&local_x) {
            let chosen = !matches!(kernel.local, Local::Fixed(_));
            if n > core.max_local || (chosen && (n == 0 || n % 32 != 0 || n > MOST_THREADS)) {
                return Err(fault(format!(
                    "`{}` with work groups of {n} invocations: `{}` runs at most {}, and the \
                     kernel is written for whole 32s up to {MOST_THREADS}",
                    kernel.name, core.name, core.max_local
                )));
            }
        }
        // `gpu` owns what has been created so far, so an early return frees it.
        let mut gpu = Gpu {
            core,
            pipelines: local_x
                .iter()
                .map(|&local_x| Pipeline {
                    raw: vk::Pipeline::null(),
                    layout: vk::PipelineLayout::null(),
                    set_layout: vk::DescriptorSetLayout::null(),
                    local_x,
                    // Until the module has been read: every buffer.
                    writes: u32::MAX,
                })
                .collect(),
            recorder: Mutex::new(Recorder {
                cmd_pool: vk::CommandPool::null(),
                cmd: vk::CommandBuffer::null(),
                fence: vk::Fence::null(),
                sets: vk::DescriptorPool::null(),
                max_calls: max_calls.max(1),
                passes: 0,
                trace: None,
            }),
            native_half: false,
            fused: false,
        };
        let device = gpu.core.device.clone();
        // The self-tests first: what two of them find decides how the others are built.
        let selftests = [
            Kernel::HalfSelftest as usize,
            Kernel::LoopSelftest as usize,
            Kernel::FmaSelftest as usize,
        ];
        for &index in &selftests {
            gpu.build(index, &modules[index])?;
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

        gpu.native_half = gpu.native_halves()?;
        gpu.fused = gpu.fused_fma()?;
        for (index, words) in modules.iter().enumerate() {
            if !selftests.contains(&index) {
                gpu.build(index, words)?;
            }
        }
        Ok(gpu)
    }

    /// Builds the pipeline of `KERNELS[index]` from its SPIR-V, with the kernel's work-group
    /// size, the way it converts half floats and the way it sums as its specialization
    /// constants 0, 1 and 2 (a kernel without one of them ignores it).
    fn build(&mut self, index: usize, words: &[u32]) -> Result<()> {
        let kernel = &KERNELS[index];
        let device = self.core.device.clone();
        let name = self.core.name.clone();
        let failed = |e: vk::Result| EngineError::ShaderCompile {
            kernel: kernel.name.to_owned(),
            log: format!("`{name}` refused it: {e}"),
        };
        self.pipelines[index].writes = written_bindings(kernel.name, words, kernel.buffers)?;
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
        let constants = [
            vk::SpecializationMapEntry::default()
                .constant_id(0)
                .offset(0)
                .size(4),
            vk::SpecializationMapEntry::default()
                .constant_id(1)
                .offset(4)
                .size(4),
            vk::SpecializationMapEntry::default()
                .constant_id(2)
                .offset(8)
                .size(4),
        ];
        let mut values = [0u8; 12];
        values[..4].copy_from_slice(&self.pipelines[index].local_x.to_ne_bytes());
        values[4..8].copy_from_slice(&u32::from(self.native_half).to_ne_bytes());
        values[8..].copy_from_slice(&u32::from(self.fused).to_ne_bytes());
        let specialization = vk::SpecializationInfo::default()
            .map_entries(&constants)
            .data(&values);
        // SAFETY: every create-info lives until its call returns. Each object is stored in
        // `self.pipelines` (or destroyed) before the next fallible call, so `Drop` frees it on
        // an early return. The module is destroyed once the pipeline, which keeps its own
        // copy, exists.
        unsafe {
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(failed)?;
            self.pipelines[index].set_layout = set_layout;
            let set_layouts = [set_layout];
            let layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&set_layouts)
                        .push_constant_ranges(&ranges),
                    None,
                )
                .map_err(failed)?;
            self.pipelines[index].layout = layout;
            let module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
                .map_err(failed)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&specialization);
            let created = device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout)],
                None,
            );
            device.destroy_shader_module(module, None);
            self.pipelines[index].raw = created.map_err(|(_, e)| failed(e))?[0];
        }
        Ok(())
    }

    /// Keeps the commands of the batches from here on for [`Gpu::take_trace`], or stops
    /// keeping them. For tests: keeping them allocates.
    pub(super) fn trace(&self, on: bool) {
        lock(&self.recorder).trace = on.then(Vec::new);
    }

    /// The commands kept since [`Gpu::trace`] or the last call of this.
    pub(super) fn take_trace(&self) -> Vec<Recorded> {
        match &mut lock(&self.recorder).trace {
            Some(kept) => std::mem::take(kept),
            None => Vec::new(),
        }
    }

    /// Starts a batch of kernel calls and copies. Two of them that use the same buffer, one
    /// of them writing it, run in the order they are recorded: a memory barrier is recorded
    /// between them (see [`Uses`]). Others may run in any order or at once.
    ///
    /// A batch opens and closes with a barrier. The opening one stands between whatever an
    /// earlier command buffer on this queue wrote (a block copied into the KV pool, where
    /// copies share the compute queue) and this batch. The closing one makes what the batch
    /// wrote visible to the host. A batch is waited for before the next is submitted, which
    /// orders the two.
    pub(super) fn pass(&self) -> Result<Pass<'_>> {
        let mut rec = lock(&self.recorder);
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
        rec.passes += 1;
        let trace = rec.trace.take();
        let pass = Pass {
            gpu: self,
            rec,
            calls: Cell::new(0),
            uses: Cell::new(Uses::NONE),
            trace: RefCell::new(trace),
            recording: true,
        };
        pass.barrier();
        Ok(pass)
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
    /// What the commands since the last barrier used.
    uses: Cell<Uses>,
    /// The recorder's trace, while this batch adds to it.
    trace: RefCell<Option<Vec<Recorded>>>,
    recording: bool,
}

impl Pass<'_> {
    /// Records a command that uses `buffers` (each with whether the command may write it):
    /// the barrier it needs, if it needs one, then the command, which `record` gives to the
    /// device and which must not fail, then its uses. This is the one place that puts the
    /// three in order.
    fn command(&self, name: &'static str, buffers: &[(vk::Buffer, bool)], record: impl FnOnce()) {
        let mut uses = self.uses.get();
        if uses.needs_barrier(buffers) {
            self.barrier();
            uses.clear();
        }
        record();
        self.traced(name, buffers, None);
        uses.note(buffers);
        self.uses.set(uses);
    }

    /// Keeps a command, if commands are kept.
    fn traced(
        &self,
        name: &'static str,
        buffers: &[(vk::Buffer, bool)],
        barrier: Option<[u32; 4]>,
    ) {
        if let Some(kept) = self.trace.borrow_mut().as_mut() {
            let (mut reads, mut writes) = (Vec::new(), Vec::new());
            for written in [true, false] {
                for &(buffer, writes_it) in buffers {
                    let buffer = buffer.as_raw();
                    if writes_it == written && !writes.contains(&buffer) && !reads.contains(&buffer)
                    {
                        if written { &mut writes } else { &mut reads }.push(buffer);
                    }
                }
            }
            kept.push(Recorded {
                pass: self.rec.passes,
                name,
                reads,
                writes,
                barrier,
            });
        }
    }

    /// Orders every command recorded so far (and every earlier one on this queue) before
    /// every command that follows, and makes what the first wrote visible to the second.
    /// The order comes from the stages alone, so it holds for what the first only read.
    fn barrier(&self) {
        let write = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
        let read = vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ;
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        self.pipeline_barrier(stages, write, stages, read | write);
    }

    /// Makes what the batch wrote visible to the host, which reads the results once the
    /// batch has been waited for: waiting for a fence does not by itself.
    fn barrier_to_host(&self) {
        self.pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::HOST_READ,
        );
    }

    fn pipeline_barrier(
        &self,
        src_stages: vk::PipelineStageFlags,
        src_access: vk::AccessFlags,
        dst_stages: vk::PipelineStageFlags,
        dst_access: vk::AccessFlags,
    ) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)];
        // SAFETY: the command buffer is recording.
        unsafe {
            self.gpu.core.device.cmd_pipeline_barrier(
                self.rec.cmd,
                src_stages,
                dst_stages,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
        self.traced(
            "barrier",
            &[],
            Some([
                src_stages.as_raw(),
                barrier[0].src_access_mask.as_raw(),
                dst_stages.as_raw(),
                barrier[0].dst_access_mask.as_raw(),
            ]),
        );
    }

    /// Records one call of `kernel` with `params` as its push constants and `buffers` at
    /// bindings 0, 1, ..., over the work groups of `grid`.
    ///
    /// `P` must be a `repr(C)` struct of 32-bit fields, as the kernel declares it.
    pub(super) fn run<P: Copy>(
        &self,
        kernel: Kernel,
        params: &P,
        buffers: &[&Buf],
        grid: Grid,
    ) -> Result<()> {
        let core = &self.gpu.core;
        let device = &core.device;
        let def = &KERNELS[kernel as usize];
        let pipeline = &self.gpu.pipelines[kernel as usize];
        assert_eq!(buffers.len(), def.buffers, "{}", def.name);
        assert_eq!(size_of::<P>(), def.params as usize, "{}", def.name);
        let groups = match grid {
            Grid::Threads([x, y, z]) => [x.div_ceil(pipeline.local_x as usize), y, z],
            Grid::Groups(groups) => groups,
        };
        for (asked, allowed) in groups.iter().zip(core.max_groups) {
            if *asked > allowed as usize {
                return Err(fault(format!(
                    "`{}` over {grid:?}: `{}` runs at most {:?} work groups at once",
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
        // Nothing below fails: the barrier, if one is needed, and then the call.
        let mut used = [(vk::Buffer::null(), false); MAX_BUFFERS];
        for (i, (slot, buffer)) in used.iter_mut().zip(buffers).enumerate() {
            *slot = (buffer.raw, pipeline.writes & (1 << i) != 0);
        }
        // SAFETY: the command buffer is recording and the lock gives exclusive use of it; the
        // set was just allocated and is not in use; the buffers outlive the batch, which the
        // backend waits for before it returns.
        self.command(def.name, &used[..buffers.len()], || unsafe {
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
        });
        Ok(())
    }

    /// Records a copy of the first `len` bytes of `src` to the start of `dst`.
    pub(super) fn copy(&self, src: &Buf, dst: &Buf, len: usize) {
        assert!(len <= src.len && len <= dst.len);
        if len == 0 {
            return;
        }
        let region = [vk::BufferCopy::default().size(len as u64)];
        let used = [(src.raw, false), (dst.raw, true)];
        // SAFETY: the command buffer is recording; the range is inside both buffers, which
        // are different buffers.
        self.command("copy", &used, || unsafe {
            self.gpu
                .core
                .device
                .cmd_copy_buffer(self.rec.cmd, src.raw, dst.raw, &region);
        });
    }

    /// Submits the calls and waits for them.
    pub(super) fn finish(mut self) -> Result<()> {
        self.barrier_to_host();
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
        if let Some(kept) = self.trace.get_mut().take() {
            self.rec.trace = Some(kept);
        }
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

    /// Work groups every device runs.
    const SMALL: Threads = Threads {
        matrix: 128,
        norm: 128,
        combine: 64,
    };

    /// The kernels whose work-group size the backend chooses declare the constant it is set
    /// through, and the others do not: a SPIR-V module names a specialization constant by
    /// decorating it `SpecId` (decoration 1), and 0 is the work-group size.
    #[test]
    fn the_kernels_the_backend_sizes_are_the_ones_that_can_be_sized() {
        for kernel in &KERNELS {
            let words = spirv_words(kernel.name, kernel.spirv).unwrap();
            let mut sized = false;
            let mut at = 5;
            while at < words.len() {
                let (count, op) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
                assert!(count > 0 && at + count <= words.len(), "{}", kernel.name);
                // OpDecorate <target> SpecId <id>
                if op == 71 && count == 4 && words[at + 2] == 1 && words[at + 3] == 0 {
                    sized = true;
                }
                at += count;
            }
            assert_eq!(
                sized,
                !matches!(kernel.local, Local::Fixed(_)),
                "{}",
                kernel.name
            );
        }
    }

    /// What each kernel may write, as its module says it: the bindings without `readonly`
    /// in its source. A kernel that gains a written buffer changes this table, and with it
    /// where a batch needs barriers.
    #[test]
    fn the_kernels_write_the_buffers_their_sources_say() {
        for kernel in &KERNELS {
            let expected = match kernel.name {
                // x (to which the residual is added) and the normalised output.
                "fused_rmsnorm_residual" => 0b0101,
                "rope_inplace" | "swiglu" | "loop_selftest" => 0b1,
                "kv_store" => 0b0100,
                "paged_attention_v2" | "paged_attention_combine" => 0b10,
                "half_selftest" => 0b1110,
                "fma_selftest" => 0b110,
                name if name.starts_with("fused_dequant_gem") => 0b0100,
                other => panic!("no entry for `{other}`"),
            };
            let words = spirv_words(kernel.name, kernel.spirv).unwrap();
            let writes = written_bindings(kernel.name, &words, kernel.buffers).unwrap();
            assert_eq!(writes, expected, "{}: {writes:#b}", kernel.name);
        }
    }

    /// A SPIR-V module of `instructions`, each an opcode and its operands.
    fn module(instructions: &[&[u32]]) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0000, 0, 100, 0];
        for i in instructions {
            words.push(((i.len() as u32) << 16) | i[0]);
            words.extend_from_slice(&i[1..]);
        }
        words
    }

    /// A storage buffer `variable` at `binding`, a block (`variable + 1`) of `members`.
    fn block(variable: u32, binding: u32, members: u32) -> Vec<Vec<u32>> {
        let (block, pointer) = (variable + 1, variable + 2);
        let mut fields = vec![30, block];
        fields.extend(std::iter::repeat_n(6, members as usize));
        vec![
            vec![71, variable, 33, binding],
            fields,
            vec![32, pointer, 12, block],
            vec![59, pointer, variable, 12],
        ]
    }

    fn writes_of(parts: &[Vec<u32>], buffers: usize) -> Result<u32> {
        let parts: Vec<&[u32]> = parts.iter().map(Vec::as_slice).collect();
        written_bindings("test", &module(&parts), buffers)
    }

    #[test]
    fn a_buffer_is_read_only_if_all_of_it_is_declared_so() {
        const NON_WRITABLE: u32 = 24;
        // No qualifier: written. A binding the module does not name: written.
        assert_eq!(writes_of(&block(10, 0, 1), 1).unwrap(), 0b1);
        assert_eq!(writes_of(&block(10, 0, 0), 1).unwrap(), 0b1);
        assert_eq!(writes_of(&block(10, 1, 1), 3).unwrap(), 0b111);
        assert_eq!(writes_of(&[], 2).unwrap(), 0b11);

        // Every member read only: read only. One of two: written.
        let mut sealed = block(10, 1, 2);
        sealed.push(vec![72, 11, 0, NON_WRITABLE]);
        assert_eq!(writes_of(&sealed, 2).unwrap(), 0b11);
        sealed.push(vec![72, 11, 1, NON_WRITABLE]);
        assert_eq!(writes_of(&sealed, 2).unwrap(), 0b01);
        // The same decoration on another block's member does not count.
        let mut other = block(10, 0, 1);
        other.push(vec![72, 21, 0, NON_WRITABLE]);
        assert_eq!(writes_of(&other, 1).unwrap(), 0b1);

        // The variable read only: read only, whatever its members say.
        let mut variable = block(10, 0, 2);
        variable.push(vec![71, 10, NON_WRITABLE]);
        assert_eq!(writes_of(&variable, 1).unwrap(), 0);

        // Two variables at one binding: written if either may be.
        let mut two = block(10, 0, 1);
        two.push(vec![72, 11, 0, NON_WRITABLE]);
        assert_eq!(writes_of(&two, 1).unwrap(), 0);
        two.extend(block(20, 0, 1));
        assert_eq!(writes_of(&two, 1).unwrap(), 0b1);

        // An array of blocks is its block.
        let array = vec![
            vec![71, 10, 33, 0],
            vec![30, 11, 6],
            vec![72, 11, 0, NON_WRITABLE],
            vec![29, 13, 11],
            vec![28, 14, 13, 7],
            vec![32, 12, 12, 14],
            vec![59, 12, 10, 12],
        ];
        assert_eq!(writes_of(&array, 1).unwrap(), 0);

        // A variable of another storage class (2: a uniform) is not a storage buffer.
        let mut uniform = block(10, 0, 1);
        uniform.push(vec![72, 11, 0, NON_WRITABLE]);
        uniform[3][3] = 2;
        assert_eq!(writes_of(&uniform, 1).unwrap(), 0b1);

        // The variable read only: only that variable.
        let mut another = block(10, 0, 1);
        another.push(vec![71, 20, NON_WRITABLE]);
        assert_eq!(writes_of(&another, 1).unwrap(), 0b1);

        // A module that says what it binds in a way that is not read: every buffer may be
        // written, also one that is declared read only. A decoration group, a group of
        // member decorations, a `BufferBlock` (decoration 3) and an untyped variable.
        for unread in [
            vec![74, 30, 10],
            vec![75, 30, 11, 0],
            vec![71, 11, 3],
            vec![4418, 40, 41, 12],
        ] {
            let mut module = block(10, 0, 1);
            module.push(vec![72, 11, 0, NON_WRITABLE]);
            assert_eq!(writes_of(&module, 2).unwrap(), 0b10, "{unread:?}");
            module.push(unread.clone());
            assert_eq!(writes_of(&module, 2).unwrap(), 0b11, "{unread:?}");
        }

        // A buffer past the ones the backend binds, one without a binding, and words that
        // are not instructions: one cut short, and one of no words at all.
        let err = writes_of(&block(10, 2, 1), 2).unwrap_err().to_string();
        assert!(err.contains("binds a buffer at 2"), "{err}");
        let unbound = block(10, 0, 1).split_off(1);
        let err = writes_of(&unbound, 1).unwrap_err().to_string();
        assert!(err.contains("without a binding"), "{err}");
        let mut cut = module(&[&[71, 10, 33, 0]]);
        cut.pop();
        let err = written_bindings("test", &cut, 1).unwrap_err().to_string();
        assert!(err.contains("not the start of an instruction"), "{err}");
        let mut empty = module(&[&[71, 10, 33, 0]]);
        empty.insert(5, 71);
        let err = written_bindings("test", &empty, 1).unwrap_err().to_string();
        assert!(
            err.contains("word 5 is not the start of an instruction"),
            "{err}"
        );

        // Array types that contain themselves, alone or through each other.
        for arrays in [
            vec![vec![29, 13, 13]],
            vec![vec![29, 13, 14], vec![28, 14, 13, 7]],
        ] {
            let mut cyclic = vec![
                vec![71, 10, 33, 0],
                vec![32, 12, 12, 13],
                vec![59, 12, 10, 12],
            ];
            cyclic.extend(arrays);
            let err = writes_of(&cyclic, 1).unwrap_err().to_string();
            assert!(err.contains("contains itself"), "{err}");
        }
        // ... and as many arrays as the module has, one inside the other.
        let nested = vec![
            vec![71, 10, 33, 0],
            vec![30, 11, 6],
            vec![72, 11, 0, NON_WRITABLE],
            vec![29, 13, 11],
            vec![28, 14, 13, 7],
            vec![28, 15, 14, 7],
            vec![32, 12, 12, 15],
            vec![59, 12, 10, 12],
        ];
        assert_eq!(writes_of(&nested, 1).unwrap(), 0);
    }

    fn buffer(n: u64) -> vk::Buffer {
        vk::Buffer::from_raw(n)
    }

    /// Records `commands` (each a list of buffers and whether it writes them) through a
    /// [`Uses`], as a batch does, and says before which a barrier was recorded.
    fn barriers(commands: &[Vec<(u64, bool)>]) -> Vec<bool> {
        let mut uses = Uses::NONE;
        commands
            .iter()
            .map(|command| {
                let command: Vec<_> = command.iter().map(|&(b, w)| (buffer(b), w)).collect();
                let needed = uses.needs_barrier(&command);
                if needed {
                    uses.clear();
                }
                uses.note(&command);
                needed
            })
            .collect()
    }

    #[test]
    fn a_barrier_goes_before_a_write_of_a_used_buffer_or_a_read_of_a_written_one() {
        let (r, w) = (false, true);
        // Reads of one buffer need no order.
        assert_eq!(
            barriers(&[vec![(1, r)], vec![(1, r)], vec![(1, r)]]),
            [false; 3]
        );
        // A read after a write, a write after a write, a write after a read.
        assert_eq!(barriers(&[vec![(1, w)], vec![(1, r)]]), [false, true]);
        assert_eq!(barriers(&[vec![(1, w)], vec![(1, w)]]), [false, true]);
        assert_eq!(barriers(&[vec![(1, r)], vec![(1, w)]]), [false, true]);
        // Other buffers do not matter, and a barrier clears what came before it: the third
        // command's read of 1 follows the barrier before the second.
        assert_eq!(
            barriers(&[
                vec![(1, w), (2, r)],
                vec![(3, w), (2, r)],
                vec![(4, w), (2, r)]
            ]),
            [false; 3]
        );
        assert_eq!(
            barriers(&[vec![(1, w)], vec![(1, r), (2, w)], vec![(1, r), (3, w)]]),
            [false, true, false]
        );
        // ... but what the command after a barrier used is kept.
        assert_eq!(
            barriers(&[vec![(1, w)], vec![(1, r), (2, w)], vec![(2, r)]]),
            [false, true, true]
        );
        // A buffer a command both reads and writes is written, whichever comes first.
        assert_eq!(
            barriers(&[vec![(1, r), (1, w)], vec![(1, r)]]),
            [false, true]
        );
        assert_eq!(
            barriers(&[vec![(1, w), (1, r)], vec![(1, r)]]),
            [false, true]
        );
        // A buffer read twice and then written.
        assert_eq!(
            barriers(&[vec![(1, r)], vec![(1, r)], vec![(1, w)], vec![(1, r)]]),
            [false, false, true, true]
        );
    }

    /// A list that is full gets a barrier and starts again with the command's own buffers.
    #[test]
    fn a_full_list_of_used_buffers_is_a_barrier() {
        let (r, w) = (false, true);
        let distinct =
            |from: u64, n: u64| -> Vec<(u64, bool)> { (from..from + n).map(|b| (b, r)).collect() };
        // Sixteen buffers fit; a seventeenth does not, and the buffers of the command it
        // came with are noted after the barrier: its written one conflicts next.
        let mut commands = vec![distinct(100, 6), distinct(200, 6), distinct(300, 4)];
        commands.push(vec![(1, r)]);
        commands.push(vec![(1, w)]);
        assert_eq!(barriers(&commands), [false, false, false, true, true]);
        for free in 1..=6u64 {
            // `free` places are left; a command of three buffers, the last written.
            let mut commands = vec![distinct(100, 6), distinct(200, 6)];
            commands.push(distinct(300, 4 - free.min(4)));
            if free > 4 {
                commands = vec![distinct(100, 6), distinct(200, 16 - 6 - free)];
            }
            commands.push(vec![(1, r), (2, r), (3, w)]);
            commands.push(vec![(3, r)]);
            let got = barriers(&commands);
            let n = got.len();
            assert_eq!(got[n - 2], free < 3, "{free} places");
            assert!(got[n - 1], "the write is remembered with {free} places");
        }
    }

    /// Random batches, checked the slow way: between every two commands that use the same
    /// buffer, one of them writing it, lies a barrier; and a barrier stands only where the
    /// command conflicts with one since the last barrier or the list was full.
    #[test]
    fn every_two_uses_that_need_an_order_have_a_barrier_between_them() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let (mut with, mut without, mut full) = (0, 0, 0);
        for round in 0..2000 {
            // Few buffers: many conflicts. Many: full lists.
            let pool = [3, 6, 12, 40, 400][round % 5];
            let commands: Vec<Vec<(u64, bool)>> = (0..40)
                .map(|_| {
                    (0..1 + next(MAX_BUFFERS as u64))
                        .map(|_| (1 + next(pool), next(4) == 0))
                        .collect()
                })
                .collect();
            let got = barriers(&commands);
            let conflict = |i: usize, j: usize| {
                commands[i]
                    .iter()
                    .any(|a| commands[j].iter().any(|b| a.0 == b.0 && (a.1 || b.1)))
            };
            for j in 0..commands.len() {
                for i in 0..j {
                    if conflict(i, j) {
                        assert!(got[i + 1..=j].contains(&true), "round {round}: {i} and {j}");
                    }
                }
                // The commands since the last barrier before `j`.
                let since = got[..j].iter().rposition(|&b| b).unwrap_or(0);
                let mut used: Vec<u64> = commands[since..j].iter().flatten().map(|b| b.0).collect();
                used.sort_unstable();
                used.dedup();
                let conflicts = (since..j).any(|i| conflict(i, j));
                let no_room = used.len() + commands[j].len() > TRACKED;
                assert_eq!(got[j], conflicts || no_room, "round {round}: {j}");
                with += usize::from(got[j]);
                without += usize::from(!got[j]);
                full += usize::from(no_room && !conflicts);
            }
        }
        // Each kind of outcome was seen often.
        assert!(
            with > 5000 && without > 5000 && full > 500,
            "{with} {without} {full}"
        );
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
        let err = Gpu::with_kernels(core(), 4, SMALL, |k| {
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

    // Vulkan's numbers for the stages and accesses of the two kinds of barrier.
    const COMPUTE_AND_TRANSFER: u32 = 0x800 | 0x1000;
    const SHADER_AND_TRANSFER_WRITE: u32 = 0x40 | 0x1000;
    const SHADER_AND_TRANSFER_READ: u32 = 0x20 | 0x800;
    /// Orders what came before it, on the compute and transfer stages, before what follows.
    const ORDER: Option<[u32; 4]> = Some([
        COMPUTE_AND_TRANSFER,
        SHADER_AND_TRANSFER_WRITE,
        COMPUTE_AND_TRANSFER,
        SHADER_AND_TRANSFER_READ | SHADER_AND_TRANSFER_WRITE,
    ]);
    /// Makes what the batch wrote visible to reads on the host (stage 0x4000, access 0x2000).
    const TO_HOST: Option<[u32; 4]> = Some([
        COMPUTE_AND_TRANSFER,
        SHADER_AND_TRANSFER_WRITE,
        0x4000,
        0x2000,
    ]);

    fn said(commands: &[Recorded]) -> Vec<(&'static str, Option<[u32; 4]>)> {
        commands.iter().map(|c| (c.name, c.barrier)).collect()
    }

    /// Copies are ordered as kernel calls are: one that reads what another wrote follows a
    /// barrier, two that read the same buffer need none, and a batch opens with a barrier
    /// and closes with the one to the host.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn device_copies_are_ordered_like_kernel_calls() {
        let core = core();
        let gpu = Gpu::new(core.clone(), 2, SMALL).unwrap();
        let from = core.alloc(64, Place::Staging, false, "test").unwrap();
        let [a, b] = [(); 2].map(|()| core.alloc(64, Place::Device, true, "test").unwrap());
        let [to, to_b] = [(); 2].map(|()| core.alloc(64, Place::Staging, true, "test").unwrap());
        // SAFETY: nothing else uses the new buffer.
        unsafe { from.view_mut::<u32>(16) }
            .iter_mut()
            .zip(1..)
            .for_each(|(w, i)| *w = 0xA5A5_0000 | i);
        // Nothing is kept until it is asked for.
        let pass = gpu.pass().unwrap();
        pass.copy(&from, &a, 64);
        pass.finish().unwrap();
        assert!(gpu.take_trace().is_empty());
        gpu.trace(true);
        let pass = gpu.pass().unwrap();
        pass.copy(&from, &a, 64);
        pass.copy(&from, &b, 64);
        pass.copy(&a, &to, 64);
        pass.copy(&b, &to_b, 64);
        pass.copy(&from, &a, 64);
        pass.finish().unwrap();
        // SAFETY: the pass has finished; these are the buffers' only views.
        let (sent, got, got_b) = unsafe {
            (
                from.view::<u32>(16),
                to.view::<u32>(16),
                to_b.view::<u32>(16),
            )
        };
        assert_eq!(got, sent);
        assert_eq!(got_b, sent);

        let commands = gpu.take_trace();
        assert_eq!(
            said(&commands),
            [
                ("barrier", ORDER),
                // Two copies out of one buffer.
                ("copy", None),
                ("copy", None),
                // Reads what the first wrote; then reads what was written before that
                // barrier; then writes what the third read.
                ("barrier", ORDER),
                ("copy", None),
                ("copy", None),
                ("barrier", ORDER),
                ("copy", None),
                ("barrier", TO_HOST),
            ]
        );
        let raw = |b: &Buf| b.raw.as_raw();
        assert_eq!(commands[1].reads, [raw(&from)]);
        assert_eq!(commands[1].writes, [raw(&a)]);
        assert!(commands[0].reads.is_empty() && commands[0].writes.is_empty());
        assert!(commands.iter().all(|c| c.pass == commands[0].pass));

        // A batch that is dropped unfinished keeps the record going, and the next batch
        // starts with no buffer in use.
        let pass = gpu.pass().unwrap();
        pass.copy(&from, &a, 64);
        drop(pass);
        let pass = gpu.pass().unwrap();
        pass.copy(&a, &to, 64);
        pass.finish().unwrap();
        let said: Vec<_> = gpu
            .take_trace()
            .iter()
            .map(|c| (c.pass - commands[0].pass, c.name, c.barrier))
            .collect();
        assert_eq!(
            said,
            [
                (1, "barrier", ORDER),
                (1, "copy", None),
                (2, "barrier", ORDER),
                (2, "copy", None),
                (2, "barrier", TO_HOST),
            ]
        );
        gpu.trace(false);
        let pass = gpu.pass().unwrap();
        pass.copy(&from, &a, 64);
        pass.finish().unwrap();
        assert!(gpu.take_trace().is_empty());
    }

    /// The batches the backend runs on a device before any model, which are over before a
    /// caller can ask for a record: each reads back what its kernel wrote, behind a barrier.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn device_self_tests_read_back_behind_a_barrier() {
        let gpu = Gpu::new(core(), 2, SMALL).unwrap();
        gpu.trace(true);
        gpu.loop_budget().unwrap();
        gpu.native_halves().unwrap();
        gpu.fma_selftest().unwrap();
        let commands = gpu.take_trace();
        let read_back = [("barrier", ORDER), ("copy", None)];
        let mut expected = Vec::new();
        for (kernel, copies) in [
            ("loop_selftest", 1),
            ("half_selftest", 1),
            ("fma_selftest", 2),
        ] {
            expected.extend([("barrier", ORDER), (kernel, None)]);
            expected.extend(read_back);
            expected.extend(std::iter::repeat_n(("copy", None), copies - 1));
            expected.push(("barrier", TO_HOST));
        }
        assert_eq!(said(&commands), expected);
        let buffers = |name: &str| {
            let c = commands.iter().find(|c| c.name == name).unwrap();
            (c.reads.len(), c.writes.len())
        };
        assert_eq!(buffers("loop_selftest"), (0, 1));
        // One buffer stands in at the kernel's read-only input and at one of its outputs:
        // it is written, like the other two outputs.
        assert_eq!(buffers("half_selftest"), (0, 3));
        assert_eq!(buffers("fma_selftest"), (1, 2));
        // Each copy reads a buffer its kernel wrote.
        for (at, c) in commands
            .iter()
            .enumerate()
            .filter(|(_, c)| c.name == "copy")
        {
            let kernel = commands[..at]
                .iter()
                .rfind(|c| c.name.ends_with("_selftest"))
                .unwrap();
            assert!(kernel.writes.contains(&c.reads[0]), "command {at}");
        }
    }

    /// What a kernel may write is read from the module the device is given, not from the
    /// one this crate ships: with a `swiglu` whose second buffer is no longer declared
    /// `readonly`, a copy out of that buffer follows a barrier.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn device_a_kernels_writes_are_those_of_the_module_it_was_built_from() {
        let shipped = KERNELS[Kernel::Swiglu as usize].spirv;
        assert_eq!(KERNELS[Kernel::Swiglu as usize].name, "swiglu");
        let words = spirv_words("swiglu", shipped).unwrap();
        // Without its one `OpMemberDecorate <block> <member> NonWritable`.
        let mut patched = words[..5].to_vec();
        let (mut at, mut removed) = (5, 0);
        while at < words.len() {
            let (count, op) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
            if op == 72 && count == 4 && words[at + 3] == 24 {
                removed += 1;
            } else {
                patched.extend_from_slice(&words[at..at + count]);
            }
            at += count;
        }
        assert_eq!(removed, 1);
        assert_eq!(written_bindings("swiglu", &words, 2).unwrap(), 0b01);
        assert_eq!(written_bindings("swiglu", &patched, 2).unwrap(), 0b11);
        // Kept for the rest of the test run: the kernels handed over live as long as the
        // table of shipped ones.
        let patched: &'static [u8] = patched
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>()
            .leak();

        let core = core();
        for (module, barrier) in [(shipped, false), (patched, true)] {
            let gpu = Gpu::with_kernels(core.clone(), 2, SMALL, |k| {
                if k.name == "swiglu" { module } else { k.spirv }
            })
            .unwrap();
            let [gate, up] = [(); 2].map(|()| core.alloc(64, Place::Device, true, "test").unwrap());
            let host = core.alloc(64, Place::Staging, true, "test").unwrap();
            gpu.trace(true);
            let pass = gpu.pass().unwrap();
            pass.run(
                Kernel::Swiglu,
                &[16u32, 1],
                &[&gate, &up],
                Grid::Threads([16, 1, 1]),
            )
            .unwrap();
            pass.copy(&up, &host, 64);
            pass.finish().unwrap();
            let mut expected = vec![("barrier", ORDER), ("swiglu", None)];
            expected.extend(barrier.then_some(("barrier", ORDER)));
            expected.extend([("copy", None), ("barrier", TO_HOST)]);
            assert_eq!(said(&gpu.take_trace()), expected);
        }
    }

    #[test]
    #[ignore = "needs a Vulkan device"]
    fn device_buffers_are_zeroed_and_limits_are_enforced() {
        let core = core();
        let gpu = Gpu::new(core.clone(), 2, SMALL).unwrap();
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
        let grid = Grid::Threads([16, 1, 1]);
        pass.run(Kernel::Swiglu, &params, &[&a, &b], grid).unwrap();
        pass.run(Kernel::Swiglu, &params, &[&a, &b], grid).unwrap();
        let err = pass
            .run(Kernel::Swiglu, &params, &[&a, &b], grid)
            .unwrap_err();
        assert!(err.to_string().contains("more kernel calls"), "{err}");
        let too_many = core.max_groups[1] as usize + 1;
        for grid in [
            Grid::Threads([16, too_many, 1]),
            Grid::Groups([1, too_many, 1]),
        ] {
            let err = pass
                .run(Kernel::Swiglu, &params, &[&a, &b], grid)
                .unwrap_err();
            assert!(err.to_string().contains("work groups"), "{err}");
        }
        drop(pass);
        let pass = gpu.pass().unwrap();
        pass.run(Kernel::Swiglu, &params, &[&a, &b], grid).unwrap();
        pass.finish().unwrap();

        // Work groups the device does not run, or the kernels are not written for, are
        // refused before a kernel is built with them.
        for threads in [
            Threads {
                matrix: core.max_local + 32,
                ..SMALL
            },
            Threads { norm: 100, ..SMALL },
            Threads {
                combine: 0,
                ..SMALL
            },
        ] {
            let err = Gpu::new(core.clone(), 2, threads).err().expect("refused");
            assert!(err.to_string().contains("work groups of"), "{err}");
        }
        assert_eq!(core.most_threads(u32::MAX) % 32, 0);
        assert!(core.most_threads(u32::MAX) >= NEEDS_THREADS);
        assert!(core.most_threads(u32::MAX) <= MOST_THREADS.min(core.max_local));
        assert_eq!(core.most_threads(100), 96);
        assert_eq!(core.most_threads(1), 32);
    }

    /// The device either runs a long loop whole or says how far it got, and what it says is
    /// the same twice.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn the_loop_budget_of_the_device_is_measured() {
        let core = core();
        let gpu = Gpu::new(core.clone(), 2, SMALL).unwrap();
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

    /// A multiply-add that is not fused is found by the check the backend makes of a device's
    /// `fma()`, and one that is fused passes it.
    #[test]
    fn an_unfused_multiply_add_is_found() {
        let cases = fma_cases();
        assert_eq!(cases.len(), 3 * FMA_CASES);
        // Numbers below 2^8 in size, and products of two of them.
        assert!(cases.iter().all(|x| x.is_finite() && x.abs() <= 65536.0));
        let results = |f: fn(f32, f32, f32) -> f32| -> Vec<u32> {
            cases
                .chunks_exact(3)
                .map(|c| f(c[0], c[1], c[2]).to_bits())
                .collect()
        };
        let fused = results(|a, b, c| a.mul_add(b, c));
        let unfused = results(|a, b, c| a * b + c);
        assert_eq!(first_unfused(&cases, &fused), None);
        // The first case: the product is a tie that rounds down to what `c` takes away.
        let small = 2f32.powi(-24);
        assert_eq!(first_unfused(&cases, &unfused), Some((0, 0.0, small)));
        // Not that case alone: a device that fuses some of the time is found too.
        let differ = fused.iter().zip(&unfused).filter(|(f, u)| f != u).count();
        assert!(
            differ > FMA_CASES / 3,
            "{differ} of {FMA_CASES} cases differ"
        );
        let mut one_wrong = fused.clone();
        one_wrong[FMA_CASES - 1] ^= 1;
        assert_eq!(
            first_unfused(&cases, &one_wrong).map(|(case, ..)| case),
            Some(FMA_CASES - 1)
        );
    }

    /// The device's `fma()` is checked when the kernels are built, and the result is one of
    /// the two the check knows: every case fused, or not.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn device_fused_multiply_adds_are_checked() {
        let core = core();
        let gpu = Gpu::new(core.clone(), 2, SMALL).unwrap();
        let wrong = gpu.fma_selftest().unwrap();
        assert_eq!(gpu.fused(), wrong.is_none(), "{wrong:?}");
        match wrong {
            None => println!(
                "`{}`: fma() is a fused multiply-add on floats and vectors, and the matrix \
                 kernels use it",
                core.name()
            ),
            Some((form, [a, b, c], got, want)) => println!(
                "`{}`: fma() on {form} gives {got:e} for {a:e} * {b:e} + {c:e}, not the fused \
                 {want:e}; the matrix kernels round every product and sum",
                core.name()
            ),
        }
    }

    /// The kernels convert half floats in integer arithmetic, or leave halves to the device
    /// where its own conversion is exact. This checks the first on the device: every half to
    /// its float exactly, and floats to the nearest half, ties to even, as the host does. And
    /// that the kernels were built to use the device's conversion exactly when it is exact.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn device_half_floats_convert_as_they_do_on_the_host() {
        let core = core();
        let gpu = Gpu::new(core.clone(), 2, SMALL).unwrap();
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
        let native = core.alloc(65_536 * 4, Place::Device, true, "test").unwrap();
        let native_host = core
            .alloc(65_536 * 4, Place::Staging, true, "test")
            .unwrap();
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
            &[&input, &exact, &halves, &native],
            Grid::Threads([count.max(65_536), 1, 1]),
        )
        .unwrap();
        pass.copy(&native, &native_host, 65_536 * 4);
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
        // SAFETY: the pass has finished; nothing else views the buffer.
        let native = unsafe { native_host.view::<u32>(65_536) };
        let wrong = first_wrong_half(native);
        assert_eq!(gpu.native_half(), wrong.is_none(), "{wrong:?}");
        println!(
            "{count} floats and 65536 halves convert on `{}` as on the host; its own \
             conversion of halves is {}",
            core.name(),
            match wrong {
                None => "exact, and the kernels use it".to_owned(),
                Some((half, got, want)) => format!(
                    "not ({half:#06x} becomes {got:e}, not {want:e}), and the kernels do not \
                     use it"
                ),
            }
        );
    }
}
