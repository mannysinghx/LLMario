//! The Metal objects the backend uses: the device, the compiled kernels, buffers, and one
//! command buffer per batch.

use super::NAME;
use crate::f16::first_wrong_half;
use engine_core::{EngineError, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLGPUFamily, MTLHazardTrackingMode,
    MTLLanguageVersion, MTLLibrary, MTLResidencySet, MTLResidencySetDescriptor, MTLResource,
    MTLResourceOptions, MTLSize,
};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// The kernels, in the order of [`KERNEL_NAMES`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kernel {
    Norm,
    Rope,
    KvStore,
    Attention,
    AttentionCombine,
    Swiglu,
    SplitQueryGate,
    OutputGate,
    MoeRoute,
    MoeSharedGate,
    MoeCombine,
    HcDownFinish,
    HcMixed,
    HcCombine,
    SplitColumns,
    DeltaConv,
    DeltaL2,
    DeltaRule,
    PleGate,
    PleConv,
    IndexStoreRaw,
    IndexPoolKeys,
    IndexSelect,
    /// What the GPU does with half floats: run once when the kernels are compiled, and by
    /// this module's test.
    HalfSelftest,
    GemvF32,
    GemvF16,
    GemvBf16,
    GemvQ4_0,
    GemvQ5_0,
    GemvQ8_0,
    GemvQ4K,
    GemvQ5K,
    GemvQ6K,
    GemmF32,
    GemmF16,
    GemmBf16,
    GemmQ4_0,
    GemmQ5_0,
    GemmQ8_0,
    GemmQ4K,
    GemmQ5K,
    GemmQ6K,
    MoeGroup,
    GroupedQ4K,
    GroupedQ5K,
    GroupedQ6K,
    DeltaSimd128,
    DeltaRows128,
    DeltaGate128,
    DenseSimdQ8,
    WideQ8,
    NarrowQ8,
    LargeQ8,
    SplitQ8,
    AdaptiveQ4K,
    AdaptiveQ5K,
    AdaptiveQ6K,
    FusedQ4K,
    FusedQ5K,
    FusedQ6K,
    PairedQ4K,
    PairedQ5K,
}

pub(super) const KERNEL_NAMES: [&str; 62] = [
    "fused_rmsnorm_residual",
    "rope_inplace",
    "kv_store",
    "paged_attention_v2",
    "paged_attention_combine",
    "swiglu",
    "split_query_gate",
    "output_gate",
    "moe_route",
    "moe_shared_gate",
    "moe_combine",
    "hc_down_finish",
    "hc_mixed",
    "hc_combine",
    "split_columns",
    "delta_conv",
    "delta_l2",
    "delta_rule",
    "ple_gate",
    "ple_conv",
    "index_store_raw",
    "index_pool_keys",
    "index_select",
    "half_selftest",
    "fused_dequant_gemv_f32",
    "fused_dequant_gemv_f16",
    "fused_dequant_gemv_bf16",
    "fused_dequant_gemv_q4_0",
    "fused_dequant_gemv_q5_0",
    "fused_dequant_gemv_q8_0",
    "fused_dequant_gemv_q4_k",
    "fused_dequant_gemv_q5_k",
    "fused_dequant_gemv_q6_k",
    "fused_dequant_gemm_f32",
    "fused_dequant_gemm_f16",
    "fused_dequant_gemm_bf16",
    "fused_dequant_gemm_q4_0",
    "fused_dequant_gemm_q5_0",
    "fused_dequant_gemm_q8_0",
    "fused_dequant_gemm_q4_k",
    "fused_dequant_gemm_q5_k",
    "fused_dequant_gemm_q6_k",
    "moe_group",
    "grouped_q4_k",
    "grouped_q5_k",
    "grouped_q6_k",
    "delta_simd128",
    "delta_rows128",
    "delta_gate128",
    "dense_simd_q8_0",
    "wide_q8",
    "narrow_q8",
    "large_q8",
    "split_q8",
    "adaptive_q4_k",
    "adaptive_q5_k",
    "adaptive_q6_k",
    "fused_q4_k",
    "fused_q5_k",
    "fused_q6_k",
    "paired_q4_k",
    "paired_q5_k",
];

/// Threads in a threadgroup of the tile kernels (`GEMM_THREADS` in the shaders).
pub(super) const TILE_THREADS: usize = 128;

/// The kernels' source: the files of `shaders/metal`, joined.
pub(super) const SHADER_SOURCE: &str = concat!(
    include_str!("../../../../shaders/metal/common.metal"),
    include_str!("../../../../shaders/metal/rmsnorm.metal"),
    include_str!("../../../../shaders/metal/rope.metal"),
    include_str!("../../../../shaders/metal/dequant.metal"),
    include_str!("../../../../shaders/metal/fused_dequant_gemv.metal"),
    include_str!("../../../../shaders/metal/fused_dequant_gemm.metal"),
    include_str!("../../../../shaders/metal/paged_attention.metal"),
    include_str!("../../../../shaders/metal/misc.metal"),
    include_str!("../../../../shaders/metal/moe.metal"),
    include_str!("../../../../shaders/metal/grouped_moe.metal"),
    include_str!("../../../../shaders/metal/qwen4.metal"),
    include_str!("../../../../shaders/metal/prefill.metal"),
    include_str!("../../../../shaders/metal/tuned_prefill.metal"),
    include_str!("../../../../shaders/metal/sparse.metal"),
);

pub(super) fn fault(reason: String) -> EngineError {
    EngineError::Backend {
        backend: NAME,
        reason,
    }
}

fn describe(error: &NSError) -> String {
    error.localizedDescription().to_string()
}

struct Pipeline {
    state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// Threads of one SIMD group: the size of the threadgroups the kernel is dispatched with.
    width: usize,
    /// The most threads a threadgroup of the kernel may have.
    max_group: usize,
    /// The threadgroup memory a call may set ([`Grid::Shared`]): the device's limit less
    /// what the kernel declares itself, in bytes.
    max_shared: usize,
}

pub(super) struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipelines: Vec<Pipeline>,
    name: String,
    page_size: usize,
    /// The profile mode (stage 8 part A): every kernel call is its own command buffer, and
    /// its GPU time is added to its kernel's row of `profile`.
    profiling: AtomicBool,
    /// Per kernel, in the order of [`KERNEL_NAMES`]: calls and GPU seconds.
    profile: Mutex<Vec<(u64, f64)>>,
    /// Whether a pass's concurrent sections ([`Pass::concurrent`]) get a concurrent encoder.
    /// Off, they run serially in the order encoded and are checked all the same.
    concurrency: AtomicBool,
}

// SAFETY: devices, command queues and compute pipeline states are thread-safe objects (Apple's
// Metal threading documentation); the bindings leave the auto traits off only because the
// protocols carry no annotation. Command buffers and encoders, which are not thread-safe, live
// in a `Pass`, which is created and finished inside one `&mut self` call of the backend.
unsafe impl Send for Gpu {}
// SAFETY: as above.
unsafe impl Sync for Gpu {}

impl Gpu {
    /// The system's default GPU with the engine's kernels compiled.
    pub(super) fn new() -> Result<Gpu> {
        Gpu::with_source(SHADER_SOURCE)
    }

    /// As [`new`](Self::new), compiling `source`. A kernel that does not compile, or is missing
    /// from the source, is [`EngineError::ShaderCompile`].
    pub(super) fn with_source(source: &str) -> Result<Gpu> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| EngineError::Unsupported("this machine has no Metal device".into()))?;
        let name = device.name().to_string();
        // Apple7 is the M1's family: the first with the SIMD-group reductions the kernels use.
        if !device.supportsFamily(MTLGPUFamily::Apple7) {
            return Err(EngineError::Unsupported(format!(
                "the Metal backend needs an Apple-silicon GPU; `{name}` is not one"
            )));
        }
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| fault("the device gave no command queue".into()))?;

        let options = MTLCompileOptions::new();
        // Stated, so the language level never follows whichever SDK the build happened to use.
        options.setLanguageVersion(MTLLanguageVersion::Version3_0);
        // Fast math lets the compiler assume there are no NaNs and reorder sums; the backend
        // promises to report a NaN, not to hide it.
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
            .map_err(|e| EngineError::ShaderCompile {
                kernel: "the Metal kernel library".into(),
                log: describe(&e),
            })?;
        let mut pipelines = Vec::with_capacity(KERNEL_NAMES.len());
        for kernel in KERNEL_NAMES {
            let function = library
                .newFunctionWithName(&NSString::from_str(kernel))
                .ok_or_else(|| EngineError::ShaderCompile {
                    kernel: kernel.into(),
                    log: "the compiled library has no such function".into(),
                })?;
            let state = device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| EngineError::ShaderCompile {
                    kernel: kernel.into(),
                    log: describe(&e),
                })?;
            let width = state.threadExecutionWidth();
            let max_group = state.maxTotalThreadsPerThreadgroup();
            let max_shared = device
                .maxThreadgroupMemoryLength()
                .saturating_sub(state.staticThreadgroupMemoryLength());
            pipelines.push(Pipeline {
                state,
                width,
                max_group,
                max_shared,
            });
        }
        // SAFETY: `sysconf` with a valid name has no preconditions.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let gpu = Gpu {
            device,
            queue,
            pipelines,
            name,
            page_size,
            profiling: AtomicBool::new(false),
            profile: Mutex::new(vec![(0, 0.0); KERNEL_NAMES.len()]),
            concurrency: AtomicBool::new(true),
        };
        gpu.check_half_conversion()?;
        Ok(gpu)
    }

    /// The weight decoders read a block's scale with the GPU's own conversion from half to
    /// float, which is one instruction where the exact integer decoder is a dozen. This is
    /// what makes that safe: every one of the 65,536 halves, converted on this GPU, must be
    /// the float the host's exact conversion gives (the scale of a K-quant super-block is very
    /// often a subnormal half).
    fn check_half_conversion(&self) -> Result<()> {
        const HALVES: usize = 1 << 16;
        let input = self.alloc(HALVES * 4)?;
        let exact = self.alloc(HALVES * 4)?;
        let native = self.alloc(HALVES * 4)?;
        let halves = self.alloc(HALVES * 2)?;
        let pass = self.pass()?;
        pass.run(
            Kernel::HalfSelftest,
            &(HALVES as u32),
            &[(&input, 0), (&exact, 0), (&native, 0), (&halves, 0)],
            Grid::Threads(HALVES, 1, 1),
        );
        pass.finish()?;
        // SAFETY: the pass has finished, and nothing else has the buffer.
        let native = unsafe { native.view::<u32>(HALVES) };
        match first_wrong_half(native) {
            None => Ok(()),
            Some((h, got, want)) => Err(EngineError::Unsupported(format!(
                "`{}` converts the half float {h:#06x} to {got:e}, not {want:e}; the Metal \
                 weight decoders need the exact conversion",
                self.name
            ))),
        }
    }

    pub(super) fn name(&self) -> &str {
        &self.name
    }

    pub(super) fn page_size(&self) -> usize {
        self.page_size
    }

    /// The most threadgroup memory a call of `kernel` may set ([`Grid::Shared`]): the device's
    /// limit less what the kernel declares itself.
    pub(super) fn max_shared(&self, kernel: Kernel) -> usize {
        self.pipelines[kernel as usize].max_shared
    }

    /// Turns the profile mode on or off, and clears the profile. Passes begun afterwards
    /// follow the new mode. The mode changes the command buffers, never the kernels or their
    /// order, so the results are the same bits.
    pub(super) fn set_profiling(&self, on: bool) {
        let mut table = self.profile.lock().unwrap_or_else(|e| e.into_inner());
        table.fill((0, 0.0));
        self.profiling.store(on, Ordering::Relaxed);
    }

    /// Whether passes begun afterwards may run the calls of a concurrent section together (on
    /// by default). Off, a section is encoded serially in call order and still checked: for
    /// comparing one build with itself, in bits and in time.
    pub(super) fn set_concurrency(&self, on: bool) {
        self.concurrency.store(on, Ordering::Relaxed);
    }

    /// Calls and GPU seconds per kernel, in the order of [`KERNEL_NAMES`], since the profile
    /// was last cleared.
    pub(super) fn profile(&self) -> Vec<(u64, f64)> {
        self.profile
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Threads of one SIMD group of `kernel`.
    pub(super) fn width(&self, kernel: Kernel) -> usize {
        self.pipelines[kernel as usize].width
    }

    /// The most threads a threadgroup of `kernel` may have.
    pub(super) fn max_group(&self, kernel: Kernel) -> usize {
        self.pipelines[kernel as usize].max_group
    }

    fn check_len(&self, len: usize) -> Result<()> {
        let max = self.device.maxBufferLength();
        if len > max {
            return Err(fault(format!(
                "a buffer of {len} bytes was asked for; `{}` allows {max}",
                self.name
            )));
        }
        Ok(())
    }

    /// A zeroed buffer of at least `len` bytes that the host and the GPU both address.
    pub(super) fn alloc(&self, len: usize) -> Result<Buf> {
        let len = len.max(16);
        self.check_len(len)?;
        let raw = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| fault(format!("cannot allocate a buffer of {len} bytes")))?;
        tracked(&raw, len)?;
        let start = raw.contents().as_ptr() as usize;
        let buf = Buf { raw, len, start };
        // SAFETY: a new buffer of `len` bytes that nothing else refers to yet.
        unsafe { std::ptr::write_bytes(buf.ptr(), 0, len) };
        Ok(buf)
    }

    /// Makes `len` bytes of host memory at `ptr` a GPU buffer without copying them.
    ///
    /// # Safety
    /// `ptr` must be page-aligned and `len` a multiple of the page size; the whole range must
    /// stay mapped for as long as the buffer lives, readable, and writable if a kernel writes
    /// to the buffer.
    pub(super) unsafe fn wrap(&self, ptr: NonNull<u8>, len: usize) -> Result<Buf> {
        if ptr.as_ptr() as usize % self.page_size != 0 || len % self.page_size != 0 || len == 0 {
            return Err(fault(format!(
                "memory at {ptr:p}, {len} bytes, is not whole {}-byte pages",
                self.page_size
            )));
        }
        self.check_len(len)?;
        // SAFETY: the caller guarantees the range; no deallocator is given, so Metal never
        // frees memory it does not own.
        let raw = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    ptr.cast::<c_void>(),
                    len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .ok_or_else(|| {
            fault(format!(
                "cannot share {len} bytes of host memory with the GPU"
            ))
        })?;
        tracked(&raw, len)?;
        Ok(Buf {
            raw,
            len,
            start: ptr.as_ptr() as usize,
        })
    }

    /// Starts a batch of kernel calls. They run in the order they are encoded, except inside
    /// a concurrent section ([`Pass::concurrent`]).
    pub(super) fn pass(&self) -> Result<Pass<'_>> {
        let commands = self
            .queue
            .commandBuffer()
            .ok_or_else(|| fault("the queue gave no command buffer".into()))?;
        let encoder = commands
            .computeCommandEncoder()
            .ok_or_else(|| fault("the command buffer gave no compute encoder".into()))?;
        let profiling = self.profiling.load(Ordering::Relaxed);
        Ok(Pass {
            gpu: self,
            commands: RefCell::new(commands),
            encoder: RefCell::new(encoder),
            profiling,
            fault: RefCell::new(None),
            overlap: self.concurrency.load(Ordering::Relaxed) && !profiling,
            in_section: Cell::new(false),
            level: RefCell::new([NO_TOUCH; LEVEL_TOUCHES]),
            level_len: Cell::new(0),
            broken: Cell::new(false),
            #[cfg(test)]
            barriers: Cell::new(0),
        })
    }
}

/// Refuses a buffer Metal does not track. A pass orders the calls on either side of a
/// concurrent section's encoder only through Metal's tracking of the buffers they share, so
/// every buffer must be tracked (heaps would need explicit fences).
fn tracked(raw: &ProtocolObject<dyn MTLBuffer>, len: usize) -> Result<()> {
    if raw.hazardTrackingMode() == MTLHazardTrackingMode::Untracked {
        return Err(fault(format!(
            "a buffer of {len} bytes is not hazard-tracked; the passes' ordering between \
             encoders needs tracked buffers"
        )));
    }
    Ok(())
}

/// Holds the request until the backend is dropped, before releasing the
/// mapped buffers. Metal still tracks all resource dependencies normally.
pub(super) struct WeightResidency(Retained<ProtocolObject<dyn MTLResidencySet>>);

// SAFETY: only construction and exclusive destruction call into the set.
// The buffers it references remain owned by the backend throughout.
unsafe impl Send for WeightResidency {}
// SAFETY: there are no methods on a shared reference to the set.
unsafe impl Sync for WeightResidency {}

impl Drop for WeightResidency {
    fn drop(&mut self) {
        self.0.endResidency();
        self.0.removeAllAllocations();
        self.0.commit();
    }
}

impl Gpu {
    pub(super) fn request_weights<'a>(
        &self,
        buffers: impl Iterator<Item = &'a Buf>,
    ) -> Option<WeightResidency> {
        if !objc2::available!(macos = 15.0) {
            return None;
        }
        let descriptor = MTLResidencySetDescriptor::new();
        let set = match self.device.newResidencySetWithDescriptor_error(&descriptor) {
            Ok(set) => set,
            Err(e) => {
                tracing::warn!(error = %describe(&e), "Metal declined weight residency");
                return None;
            }
        };
        for buf in buffers {
            set.addAllocation(ProtocolObject::from_ref(&*buf.raw));
        }
        set.commit();
        set.requestResidency();
        Some(WeightResidency(set))
    }
}

/// A buffer the host and the GPU both address.
pub(super) struct Buf {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    /// The address of the contents, kept so a concurrent section's check makes no call into
    /// Metal per binding.
    start: usize,
}

// SAFETY: `MTLBuffer` objects are thread-safe; their contents are plain memory, and the backend
// reads or writes them only while no kernel runs (every `Pass` is waited for before it returns).
unsafe impl Send for Buf {}
// SAFETY: as above.
unsafe impl Sync for Buf {}

impl Buf {
    /// The bytes the buffer covers, `[start, end)`.
    fn span(&self) -> (usize, usize) {
        (self.start, self.start + self.len)
    }

    pub(super) fn ptr(&self) -> *mut u8 {
        self.raw.contents().as_ptr().cast()
    }

    /// The first `count` elements as `T`.
    ///
    /// # Safety
    /// No kernel may be running, no mutable view of the buffer may be alive, and `T` must be a
    /// type every bit pattern is valid for, of alignment at most 16.
    pub(super) unsafe fn view<T: Copy>(&self, count: usize) -> &[T] {
        assert!(count * size_of::<T>() <= self.len);
        // SAFETY: in bounds (checked above); the contents are page-aligned; the caller
        // guarantees the rest.
        unsafe { std::slice::from_raw_parts(self.ptr().cast::<T>(), count) }
    }

    /// The first `count` elements as `T`, writable.
    ///
    /// # Safety
    /// As [`view`](Self::view), and no other view of the buffer may be alive.
    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn view_mut<T: Copy>(&self, count: usize) -> &mut [T] {
        assert!(count * size_of::<T>() <= self.len);
        // SAFETY: as in `view`; exclusivity is the caller's guarantee.
        unsafe { std::slice::from_raw_parts_mut(self.ptr().cast::<T>(), count) }
    }
}

/// How many threads a kernel call runs.
#[derive(Debug, Clone, Copy)]
pub(super) enum Grid {
    /// One thread per point of a `(x, y, z)` grid.
    Threads(usize, usize, usize),
    /// One whole SIMD group per point of a `(x, y, z)` grid.
    Groups(usize, usize, usize),
    /// One threadgroup of the given number of threads per point of a `(x, y, z)` grid.
    Sized(usize, usize, usize, usize),
    /// As `Sized`, with the given bytes of threadgroup memory as the kernel's
    /// `[[threadgroup(0)]]` argument (rounded up to the 16 bytes Metal sets lengths in). The
    /// small-batch matrix kernels take it, and only they.
    Shared(usize, usize, usize, usize, usize),
}

impl Kernel {
    /// Whether the kernel takes threadgroup memory of a length set for each call
    /// ([`Grid::Shared`]).
    pub(super) fn takes_shared(self) -> bool {
        matches!(
            self,
            Kernel::GemvF32
                | Kernel::GemvF16
                | Kernel::GemvBf16
                | Kernel::GemvQ4_0
                | Kernel::GemvQ5_0
                | Kernel::GemvQ8_0
                | Kernel::GemvQ4K
                | Kernel::GemvQ5K
                | Kernel::GemvQ6K
        )
    }

    /// The bindings the kernel writes: bit i for `buffers[i]` of [`Pass::run`], which is
    /// `[[buffer(i + 1)]]` in the shader, declared `device` without `const`. None for a kernel
    /// not cleared to share a level of a concurrent section; calling one there is a fault.
    pub(super) fn writes(self) -> Option<u16> {
        use Kernel::*;
        match self {
            // [weights, x, y, vectors, picks]: y. fused_dequant_gemv.metal, fused_dequant_gemm.metal
            GemvF32 | GemvF16 | GemvBf16 | GemvQ4_0 | GemvQ5_0 | GemvQ8_0 | GemvQ4K | GemvQ5K
            | GemvQ6K | GemmF32 | GemmF16 | GemmBf16 | GemmQ4_0 | GemmQ5_0 | GemmQ8_0 | GemmQ4K
            | GemmQ5K | GemmQ6K => Some(0b100),
            // The gate, in place (misc.metal).
            Swiglu => Some(0b1),
            // probs too: the softmax is done in place (moe.metal).
            MoeRoute => Some(0b111),
            MoeGroup => Some(0b10),
            SplitQ8 => Some(0b1100),
            GroupedQ4K | GroupedQ5K | GroupedQ6K | DenseSimdQ8 | WideQ8 | NarrowQ8 | LargeQ8
            | AdaptiveQ4K | AdaptiveQ5K | AdaptiveQ6K | FusedQ4K | FusedQ5K | FusedQ6K
            | PairedQ4K | PairedQ5K => Some(0b100),
            // The gates (moe.metal).
            MoeSharedGate => Some(0b100),
            _ => None,
        }
    }
}

/// The threadgroup memory to set for a call of `kernel` with `grid`: for [`Grid::Shared`], its
/// bytes rounded up to 16, at most `most`. Panics if the grid sets memory for a kernel that
/// takes none or sets none for one that takes it, or if it asks for more than `most`.
fn threadgroup_memory(kernel: Kernel, grid: Grid, most: usize) -> Option<usize> {
    assert_eq!(
        matches!(grid, Grid::Shared(..)),
        kernel.takes_shared(),
        "{kernel:?} is called with threadgroup memory set for it exactly when it takes it"
    );
    let Grid::Shared(_, bytes, ..) = grid else {
        return None;
    };
    let bytes = bytes.next_multiple_of(16);
    assert!(
        bytes <= most,
        "{bytes} bytes of threadgroup memory asked for {kernel:?}; it may have {most}"
    );
    Some(bytes)
}

/// Most bindings one level of a concurrent section holds (the MoE block's widest level has
/// 3 calls of 5).
const LEVEL_TOUCHES: usize = 32;

/// One binding of a call in the current level of a concurrent section.
#[derive(Clone, Copy)]
struct Touch {
    start: usize,
    end: usize,
    writes: bool,
    kernel: Kernel,
    slot: u8,
}

const NO_TOUCH: Touch = Touch {
    start: 0,
    end: 0,
    writes: false,
    kernel: Kernel::Norm,
    slot: 0,
};

/// One command buffer being filled; in the profile mode, one per kernel call. Its calls run
/// in the order encoded, on a serial encoder, except inside a concurrent section.
pub(super) struct Pass<'a> {
    gpu: &'a Gpu,
    commands: RefCell<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    encoder: RefCell<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    /// The profile mode, as it was when the pass began.
    profiling: bool,
    /// The first failure, reported by `finish`: a profiled call's command buffer, or a
    /// concurrent section's check.
    fault: RefCell<Option<EngineError>>,
    /// Whether a concurrent section gets a concurrent encoder: the concurrency switch, off in
    /// the profile mode.
    overlap: bool,
    in_section: Cell<bool>,
    /// The bindings of the current level's calls so far: `level[..level_len]`.
    level: RefCell<[Touch; LEVEL_TOUCHES]>,
    level_len: Cell<usize>,
    /// An encoder switch failed after the old encoder was ended: nothing more may be encoded.
    broken: Cell<bool>,
    /// Barriers encoded, for the tests.
    #[cfg(test)]
    barriers: Cell<usize>,
}

/// Ends `commands`, runs it and waits for it: the seconds the GPU spent, or what went wrong.
fn submit(
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    timing: bool,
) -> Result<f64> {
    let start = timing.then(std::time::Instant::now);
    encoder.endEncoding();
    commands.commit();
    let committed = timing.then(std::time::Instant::now);
    commands.waitUntilCompleted();
    if commands.status() == MTLCommandBufferStatus::Error {
        let reason = commands
            .error()
            .map(|e| describe(&e))
            .unwrap_or_else(|| "no description".into());
        return Err(fault(format!("the GPU reported an error: {reason}")));
    }
    let gpu = commands.GPUEndTime() - commands.GPUStartTime();
    if let (Some(begin), Some(sent)) = (start, committed) {
        eprintln!(
            "submit commit_us={} wait_us={} gpu_us={:.3}",
            (sent - begin).as_micros(),
            sent.elapsed().as_micros(),
            gpu * 1e6
        );
    }
    Ok(gpu)
}

impl Pass<'_> {
    /// Encodes one call of `kernel`: `params` at buffer index 0, `buffers` (each with a byte
    /// offset) at 1, 2, ...
    pub(super) fn run<P: Copy>(
        &self,
        kernel: Kernel,
        params: &P,
        buffers: &[(&Buf, usize)],
        grid: Grid,
    ) {
        if self.broken.get() {
            return;
        }
        let pipeline = &self.gpu.pipelines[kernel as usize];
        let shared = threadgroup_memory(kernel, grid, self.gpu.max_shared(kernel));
        if self.in_section.get() {
            self.note(kernel, buffers);
        }
        let encoder = self.encoder.borrow();
        encoder.setComputePipelineState(&pipeline.state);
        // SAFETY: `params` is a live value of `size_of::<P>()` bytes, which Metal copies before
        // the call returns.
        unsafe {
            encoder.setBytes_length_atIndex(
                NonNull::from(params).cast::<c_void>(),
                size_of::<P>(),
                0,
            );
        }
        for (i, (buffer, offset)) in buffers.iter().enumerate() {
            assert!(*offset < buffer.len, "offset past the end of a buffer");
            // SAFETY: the offset is inside the buffer, and the buffer outlives the command
            // buffer: the backend owns both and waits for the pass before it returns.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&buffer.raw), *offset, i + 1);
            }
        }
        let group = MTLSize {
            width: pipeline.width,
            height: 1,
            depth: 1,
        };
        match grid {
            Grid::Threads(width, height, depth) => {
                encoder.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width,
                        height,
                        depth,
                    },
                    group,
                );
            }
            Grid::Groups(width, height, depth) => {
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width,
                        height,
                        depth,
                    },
                    group,
                );
            }
            Grid::Shared(threads, _, width, height, depth) => {
                let bytes = shared.expect("set for a Shared grid");
                // SAFETY: index 0 is the kernel's one threadgroup argument, and the length is
                // a multiple of 16 within the device's limit (`threadgroup_memory`).
                unsafe { encoder.setThreadgroupMemoryLength_atIndex(bytes, 0) };
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width,
                        height,
                        depth,
                    },
                    MTLSize {
                        width: threads,
                        height: 1,
                        depth: 1,
                    },
                );
            }
            Grid::Sized(threads, width, height, depth) => {
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width,
                        height,
                        depth,
                    },
                    MTLSize {
                        width: threads,
                        height: 1,
                        depth: 1,
                    },
                );
            }
        }
        drop(encoder);
        if self.profiling {
            self.profile_call(kernel);
        }
    }

    /// In the profile mode: runs the command buffer holding `kernel`'s call alone, adds its
    /// GPU time to the profile, and goes on in a new command buffer. A failure is kept for
    /// `finish`; the calls after it stay in the failed pass's last command buffer.
    fn profile_call(&self, kernel: Kernel) {
        if self.fault.borrow().is_some() {
            return;
        }
        let next = self.gpu.queue.commandBuffer().and_then(|c| {
            let e = c.computeCommandEncoder()?;
            Some((c, e))
        });
        let Some((commands, encoder)) = next else {
            *self.fault.borrow_mut() = Some(fault(
                "the queue gave no command buffer for a profiled call".into(),
            ));
            return;
        };
        let old_commands = self.commands.replace(commands);
        let old_encoder = self.encoder.replace(encoder);
        match submit(&old_commands, &old_encoder, false) {
            Ok(seconds) => {
                let mut table = self.gpu.profile.lock().unwrap_or_else(|e| e.into_inner());
                let row = &mut table[kernel as usize];
                row.0 += 1;
                row.1 += seconds;
            }
            Err(e) => *self.fault.borrow_mut() = Some(e),
        }
    }

    /// Runs `body` in a concurrent section. Calls between two [`Pass::barrier`]s (a level) may
    /// run in any order or together; the section's end orders all of it before every later
    /// call. Every call inside is checked: one that binds memory another call of its level
    /// writes, or writes memory another binds, is a fault `finish` returns, and a barrier is
    /// put in front of it so the GPU still computes the serial result. With the concurrency
    /// switch off or in the profile mode, the calls run serially, checked all the same.
    /// Sections do not nest.
    pub(super) fn concurrent(&self, body: impl FnOnce() -> Result<()>) -> Result<()> {
        if self.in_section.get() {
            self.keep_fault(fault("a concurrent section inside another".into()));
            return body();
        }
        if self.overlap {
            self.switch(MTLDispatchType::Concurrent)?;
        }
        self.in_section.set(true);
        self.level_len.set(0);
        let result = body();
        self.in_section.set(false);
        self.level_len.set(0);
        if self.overlap {
            self.switch(MTLDispatchType::Serial)?;
        }
        result
    }

    /// Ends a level of a concurrent section. Outside a section it does nothing: a serial
    /// pass is already ordered.
    pub(super) fn barrier(&self) {
        if self.in_section.get() {
            self.order();
        }
    }

    /// Keeps `e` for `finish` unless a fault is kept already.
    fn keep_fault(&self, e: EngineError) {
        let mut kept = self.fault.borrow_mut();
        if kept.is_none() {
            *kept = Some(e);
        }
    }

    /// Orders every call encoded so far before every later one, and starts a new level.
    fn order(&self) {
        if self.overlap {
            self.encoder
                .borrow()
                .memoryBarrierWithScope(MTLBarrierScope::Buffers);
            #[cfg(test)]
            self.barriers.set(self.barriers.get() + 1);
        }
        self.level_len.set(0);
    }

    /// Checks a call of a concurrent section against the earlier calls of its level, and adds
    /// its bindings to the level. A clash is kept as a fault and a barrier goes in first.
    fn note(&self, kernel: Kernel, buffers: &[(&Buf, usize)]) {
        let mask = match kernel.writes() {
            Some(mask) => mask,
            None => {
                self.keep_fault(fault(format!(
                    "{kernel:?} is not cleared to run in a level of a concurrent section"
                )));
                self.order();
                u16::MAX
            }
        };
        let clash = {
            let level = self.level.borrow();
            let before = &level[..self.level_len.get()];
            buffers.iter().enumerate().find_map(|(i, (buf, _))| {
                let (s, e) = buf.span();
                let w = mask >> i & 1 == 1;
                before
                    .iter()
                    .find(|t| t.start < e && s < t.end && (w || t.writes))
                    .map(|t| (i, w, *t))
            })
        };
        if let Some((i, w, t)) = clash {
            self.keep_fault(fault(format!(
                "{kernel:?} binding {i} and {:?} binding {} in one level of a concurrent \
                 section touch the same memory and {:?} writes it: a barrier is missing",
                t.kernel,
                t.slot,
                if w { kernel } else { t.kernel }
            )));
            self.order();
        }
        if self.level_len.get() + buffers.len() > LEVEL_TOUCHES {
            self.keep_fault(fault(format!(
                "more than {LEVEL_TOUCHES} bindings in one level of a concurrent section"
            )));
            self.order();
        }
        let mut level = self.level.borrow_mut();
        let mut len = self.level_len.get();
        for (i, (buf, _)) in buffers.iter().enumerate() {
            let (start, end) = buf.span();
            level[len] = Touch {
                start,
                end,
                writes: mask >> i & 1 == 1,
                kernel,
                slot: i as u8,
            };
            len += 1;
        }
        self.level_len.set(len);
    }

    /// Ends the encoder and goes on in a new one of `kind`, in the same command buffer.
    fn switch(&self, kind: MTLDispatchType) -> Result<()> {
        self.encoder.borrow().endEncoding();
        match self
            .commands
            .borrow()
            .computeCommandEncoderWithDispatchType(kind)
        {
            Some(encoder) => {
                self.encoder.replace(encoder);
                Ok(())
            }
            None => {
                self.broken.set(true);
                Err(fault("the command buffer gave no compute encoder".into()))
            }
        }
    }

    /// Submits the calls and waits for them. Returns the seconds the GPU spent (in the profile
    /// mode, on the last, empty, command buffer only: the calls' times are in the profile).
    pub(super) fn finish(self) -> Result<f64> {
        self.finish_timed(false)
    }

    pub(super) fn finish_timed(self, timing: bool) -> Result<f64> {
        if self.broken.get() {
            // The encoder is ended already and the command buffer is never committed.
            return Err(self
                .fault
                .into_inner()
                .unwrap_or_else(|| fault("an encoder switch failed".into())));
        }
        let seconds = submit(&self.commands.borrow(), &self.encoder.borrow(), timing);
        match self.fault.into_inner() {
            Some(e) => Err(e),
            None => seconds,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16::{f16_to_f32, f32_to_f16};

    #[test]
    fn weight_residency_can_be_released_and_requested_again() {
        let gpu = Gpu::new().unwrap();
        let a = gpu.alloc(16384).unwrap();
        let b = gpu.alloc(32768).unwrap();
        for _ in 0..2 {
            let request = gpu.request_weights([&a, &b].into_iter());
            if !objc2::available!(macos = 15.0) {
                assert!(request.is_none());
            }
            if let Some(request) = request {
                assert_eq!(request.0.allocationCount(), 2);
            }
        }
    }

    #[test]
    fn a_kernel_that_does_not_compile_is_an_error_naming_the_compiler_log() {
        let err = Gpu::with_source("kernel void broken(")
            .err()
            .expect("must fail");
        match err {
            EngineError::ShaderCompile { kernel, log } => {
                assert!(kernel.contains("library"), "{kernel}");
                assert!(log.contains("error"), "{log}");
            }
            other => panic!("{other}"),
        }
    }

    #[test]
    fn a_missing_kernel_is_an_error_naming_it() {
        let source = SHADER_SOURCE.replace("kernel void swiglu(", "kernel void renamed(");
        let err = Gpu::with_source(&source).err().expect("must fail");
        match err {
            EngineError::ShaderCompile { kernel, .. } => assert_eq!(kernel, "swiglu"),
            other => panic!("{other}"),
        }
    }

    // A panic inside a pass would drop a Metal encoder that was never ended, which Metal
    // stops the process for; the rule is tested on its own.
    #[test]
    fn threadgroup_memory_is_set_for_the_kernels_that_take_it_rounded_to_16() {
        let shared = |bytes| Grid::Shared(32, bytes, 1, 1, 1);
        assert_eq!(
            threadgroup_memory(Kernel::GemvQ8_0, shared(128), 32768),
            Some(128)
        );
        assert_eq!(
            threadgroup_memory(Kernel::GemvF32, shared(4), 32768),
            Some(16)
        );
        assert_eq!(
            threadgroup_memory(Kernel::GemvQ6K, shared(17), 32768),
            Some(32)
        );
        assert_eq!(
            threadgroup_memory(Kernel::GemvF32, shared(16384), 16384),
            Some(16384)
        );
        let sized = Grid::Sized(32, 1, 1, 1);
        assert_eq!(threadgroup_memory(Kernel::GemmQ8_0, sized, 32768), None);
        assert_eq!(
            threadgroup_memory(Kernel::Swiglu, Grid::Threads(1, 1, 1), 0),
            None
        );
        // Every small-batch kernel takes it; the tile kernels and the others do not.
        let gemv = [
            Kernel::GemvF32,
            Kernel::GemvF16,
            Kernel::GemvBf16,
            Kernel::GemvQ4_0,
            Kernel::GemvQ5_0,
            Kernel::GemvQ8_0,
            Kernel::GemvQ4K,
            Kernel::GemvQ5K,
            Kernel::GemvQ6K,
        ];
        for k in gemv {
            assert!(k.takes_shared(), "{k:?}");
            assert!(
                KERNEL_NAMES[k as usize].starts_with("fused_dequant_gemv_"),
                "{k:?}"
            );
        }
        let named = KERNEL_NAMES
            .iter()
            .filter(|n| n.starts_with("fused_dequant_gemv_"));
        assert_eq!(named.count(), gemv.len());
        for k in [
            Kernel::GemmF32,
            Kernel::GemmQ6K,
            Kernel::MoeRoute,
            Kernel::Norm,
        ] {
            assert!(!k.takes_shared(), "{k:?}");
        }
    }

    #[test]
    #[should_panic(expected = "exactly when it takes it")]
    fn a_small_batch_matrix_kernel_called_without_its_threadgroup_memory_panics() {
        threadgroup_memory(Kernel::GemvQ8_0, Grid::Sized(32, 1, 1, 1), 32768);
    }

    #[test]
    #[should_panic(expected = "exactly when it takes it")]
    fn threadgroup_memory_set_for_a_kernel_that_takes_none_panics() {
        threadgroup_memory(Kernel::Swiglu, Grid::Shared(32, 16, 1, 1, 1), 32768);
    }

    #[test]
    #[should_panic(expected = "bytes of threadgroup memory asked for")]
    fn more_threadgroup_memory_than_the_kernel_may_have_panics() {
        // One 16-byte step past the limit.
        threadgroup_memory(
            Kernel::GemvF32,
            Grid::Shared(32, 16384 + 16, 1, 1, 1),
            16384,
        );
    }

    /// The bindings a kernel's shader declares writable: bit N-1 for each `[[buffer(N)]]`,
    /// N >= 1, declared `device` without `const`.
    fn declared_writes(name: &str) -> u16 {
        let signature = |from: &str| {
            let at = SHADER_SOURCE.find(from).unwrap_or_else(|| panic!("{from}"));
            let rest = &SHADER_SOURCE[at..];
            rest[..rest.find('{').unwrap()].to_string()
        };
        let text = if SHADER_SOURCE.contains(&format!("GEMV_KERNEL({name},")) {
            signature("#define GEMV_KERNEL(")
        } else if SHADER_SOURCE.contains(&format!("GEMM_KERNEL({name},")) {
            signature("#define GEMM_KERNEL(")
        } else if SHADER_SOURCE.contains(&format!("GROUPED_KERNEL({name},")) {
            signature("#define GROUPED_KERNEL(")
        } else if SHADER_SOURCE.contains(&format!("ADAPTIVE_KERNEL({name},")) {
            signature("#define ADAPTIVE_KERNEL(")
        } else if SHADER_SOURCE.contains(&format!("FUSED_KERNEL({name},")) {
            signature("#define FUSED_KERNEL(")
        } else {
            signature(&format!("kernel void {name}("))
        };
        let mut mask = 0u16;
        for parameter in text.split(',') {
            let parameter = parameter.replace('\\', " ");
            let parameter = parameter
                .trim()
                .trim_start_matches(|c| c != 'd' && c != 'c');
            let Some(at) = parameter.find("[[buffer(") else {
                continue;
            };
            let index: u16 = parameter[at + 9..parameter[at..].find(')').unwrap() + at]
                .parse()
                .unwrap();
            let words: Vec<&str> = parameter.split_whitespace().collect();
            if index >= 1 && words[0] == "device" && words[1] != "const" {
                mask |= 1 << (index - 1);
            }
        }
        mask
    }

    #[test]
    fn kernel_writes_match_the_shader_source() {
        let all = [
            Kernel::GemvF32,
            Kernel::GemvF16,
            Kernel::GemvBf16,
            Kernel::GemvQ4_0,
            Kernel::GemvQ5_0,
            Kernel::GemvQ8_0,
            Kernel::GemvQ4K,
            Kernel::GemvQ5K,
            Kernel::GemvQ6K,
            Kernel::GemmF32,
            Kernel::GemmF16,
            Kernel::GemmBf16,
            Kernel::GemmQ4_0,
            Kernel::GemmQ5_0,
            Kernel::GemmQ8_0,
            Kernel::GemmQ4K,
            Kernel::GemmQ5K,
            Kernel::GemmQ6K,
            Kernel::Swiglu,
            Kernel::MoeRoute,
            Kernel::MoeSharedGate,
            Kernel::MoeGroup,
            Kernel::GroupedQ4K,
            Kernel::GroupedQ5K,
            Kernel::GroupedQ6K,
            Kernel::DenseSimdQ8,
            Kernel::WideQ8,
            Kernel::NarrowQ8,
            Kernel::LargeQ8,
            Kernel::SplitQ8,
            Kernel::AdaptiveQ4K,
            Kernel::AdaptiveQ5K,
            Kernel::AdaptiveQ6K,
            Kernel::FusedQ4K,
            Kernel::FusedQ5K,
            Kernel::FusedQ6K,
            Kernel::PairedQ4K,
            Kernel::PairedQ5K,
        ];
        for kernel in all {
            let name = KERNEL_NAMES[kernel as usize];
            assert_eq!(
                kernel.writes(),
                Some(declared_writes(name)),
                "{kernel:?} ({name})"
            );
        }
        // The parse itself, on kernels outside the table: the norm writes the residual
        // stream and its output, the combine its output.
        assert_eq!(declared_writes("fused_rmsnorm_residual"), 0b101);
        assert_ne!(declared_writes("moe_combine"), 0);
        // Kernels outside the table are not cleared.
        assert_eq!(Kernel::Norm.writes(), None);
        assert_eq!(Kernel::MoeCombine.writes(), None);
    }

    fn swiglu(pass: &Pass<'_>, gate: &Buf, up: &Buf, count: usize) {
        pass.run(
            Kernel::Swiglu,
            &(count as u32),
            &[(gate, 0), (up, 0)],
            Grid::Threads(count, 1, 1),
        );
    }

    const N: usize = 4096;

    /// Four buffers of `N` floats with distinct values.
    fn four(gpu: &Gpu) -> [Buf; 4] {
        std::array::from_fn(|b| {
            let buf = gpu.alloc(N * 4).unwrap();
            // SAFETY: a fresh buffer, no kernel running.
            let v = unsafe { buf.view_mut::<f32>(N) };
            for (i, x) in v.iter_mut().enumerate() {
                *x = ((i * 7 + b * 13) % 23) as f32 / 8.0 - 1.0;
            }
            buf
        })
    }

    fn contents(bufs: &[Buf]) -> Vec<Vec<u32>> {
        // SAFETY: no kernel running.
        bufs.iter()
            .map(|b| unsafe { b.view::<u32>(N) }.to_vec())
            .collect()
    }

    /// Runs `calls` on fresh buffers, inside a section if `section`: what `finish` gave and the
    /// buffers' bits after.
    fn case(
        gpu: &Gpu,
        section: bool,
        calls: impl Fn(&Pass<'_>, &[Buf; 4]),
    ) -> (Result<f64>, Vec<Vec<u32>>) {
        let bufs = four(gpu);
        let pass = gpu.pass().unwrap();
        if section {
            pass.concurrent(|| {
                calls(&pass, &bufs);
                Ok(())
            })
            .unwrap();
        } else {
            calls(&pass, &bufs);
        }
        let result = pass.finish();
        (result, contents(&bufs))
    }

    #[test]
    fn a_concurrent_section_opens_a_concurrent_encoder_and_returns_to_a_serial_one() {
        let kind = |gpu: &Gpu| {
            let pass = gpu.pass().unwrap();
            let before = pass.encoder.borrow().dispatchType();
            let mut inside = None;
            pass.concurrent(|| {
                inside = Some(pass.encoder.borrow().dispatchType());
                Ok(())
            })
            .unwrap();
            let after = pass.encoder.borrow().dispatchType();
            pass.finish().unwrap();
            (before, inside.unwrap(), after)
        };
        let (serial, concurrent) = (MTLDispatchType::Serial, MTLDispatchType::Concurrent);
        let gpu = Gpu::new().unwrap();
        assert_eq!(kind(&gpu), (serial, concurrent, serial));
        gpu.set_concurrency(false);
        assert_eq!(kind(&gpu), (serial, serial, serial));
        gpu.set_concurrency(true);
        gpu.set_profiling(true);
        assert_eq!(kind(&gpu), (serial, serial, serial));
    }

    #[test]
    fn a_call_that_touches_what_another_of_its_level_writes_is_a_fault() {
        let gpu = Gpu::new().unwrap();
        // Read after write: the second call reads the gate the first writes. The fault names
        // the kernels, and the barrier put in keeps the serial bits.
        let raw = |p: &Pass<'_>, b: &[Buf; 4]| {
            swiglu(p, &b[0], &b[1], N);
            swiglu(p, &b[2], &b[0], N);
        };
        let (result, bits) = case(&gpu, true, raw);
        let e = result.unwrap_err().to_string();
        assert!(
            e.contains("a barrier is missing") && e.contains("Swiglu"),
            "{e}"
        );
        assert_eq!(bits, case(&gpu, false, raw).1);
        // Write after read.
        let war = |p: &Pass<'_>, b: &[Buf; 4]| {
            swiglu(p, &b[2], &b[0], N);
            swiglu(p, &b[0], &b[1], N);
        };
        assert!(case(&gpu, true, war).0.is_err());
        // Write after write.
        let waw = |p: &Pass<'_>, b: &[Buf; 4]| {
            swiglu(p, &b[0], &b[1], N);
            swiglu(p, &b[0], &b[3], N);
        };
        assert!(case(&gpu, true, waw).0.is_err());
        // Two calls that only read the same buffer share a level.
        let reads = |p: &Pass<'_>, b: &[Buf; 4]| {
            swiglu(p, &b[0], &b[1], N);
            swiglu(p, &b[2], &b[1], N);
        };
        let (result, bits) = case(&gpu, true, reads);
        result.unwrap();
        assert_eq!(bits, case(&gpu, false, reads).1);
    }

    #[test]
    fn buffers_that_share_memory_clash_and_neighbours_do_not() {
        let gpu = Gpu::new().unwrap();
        let page = gpu.page_size();
        let layout = std::alloc::Layout::from_size_align(4 * page, page).unwrap();
        // SAFETY: a non-zero layout; freed below, after every buffer on it.
        let memory = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }).unwrap();
        let floats = page / 4;
        let up = gpu.alloc(2 * page).unwrap();
        let out = gpu.alloc(2 * page).unwrap();
        let run = |write: (usize, usize), read: (usize, usize)| {
            // SAFETY: both ranges are inside the allocation, which outlives the buffers.
            let (w, r) = unsafe {
                (
                    gpu.wrap(memory.add(write.0 * page), write.1 * page)
                        .unwrap(),
                    gpu.wrap(memory.add(read.0 * page), read.1 * page).unwrap(),
                )
            };
            let pass = gpu.pass().unwrap();
            pass.concurrent(|| {
                swiglu(&pass, &w, &up, floats);
                swiglu(&pass, &out, &r, floats);
                Ok(())
            })
            .unwrap();
            pass.finish()
        };
        // Pages 0-1 written; page 1 read through another buffer that starts elsewhere.
        assert!(run((0, 2), (1, 1)).is_err());
        // Pages 0-1 written; pages 2-3 read: neighbours, no clash.
        assert!(run((0, 2), (2, 2)).is_ok());
        // SAFETY: every buffer on the memory is dropped.
        unsafe { std::alloc::dealloc(memory.as_ptr(), layout) };
    }

    #[test]
    fn a_barrier_starts_a_new_level() {
        let gpu = Gpu::new().unwrap();
        let chain = |p: &Pass<'_>, b: &[Buf; 4]| {
            swiglu(p, &b[0], &b[1], N);
            p.barrier();
            swiglu(p, &b[2], &b[0], N);
            p.barrier();
            swiglu(p, &b[0], &b[3], N);
        };
        let (result, bits) = case(&gpu, true, chain);
        result.unwrap();
        let (serial, serial_bits) = case(&gpu, false, chain);
        serial.unwrap();
        assert_eq!(bits, serial_bits);
    }

    #[test]
    fn refusals_in_a_section_are_faults_not_panics() {
        let gpu = Gpu::new().unwrap();
        // A kernel outside the table.
        let bufs = four(&gpu);
        let pass = gpu.pass().unwrap();
        pass.concurrent(|| {
            pass.run(
                Kernel::Norm,
                // A norm of rows of 0 floats: it touches nothing.
                &[0u32; 9],
                &[(&bufs[0], 0), (&bufs[1], 0), (&bufs[2], 0), (&bufs[3], 0)],
                Grid::Groups(1, 1, 1),
            );
            Ok(())
        })
        .unwrap();
        let e = pass.finish().unwrap_err().to_string();
        assert!(e.contains("Norm") && e.contains("not cleared"), "{e}");
        // A section inside another: a fault, and the inner body still runs.
        let pass = gpu.pass().unwrap();
        let mut ran = false;
        pass.concurrent(|| {
            pass.concurrent(|| {
                ran = true;
                Ok(())
            })
        })
        .unwrap();
        // Finished before anything is asserted: a panic with the pass open would drop an
        // encoder that was never ended, which stops the process.
        let e = pass.finish().unwrap_err().to_string();
        assert!(ran);
        assert!(e.contains("inside another"), "{e}");
        // 17 calls reading one buffer and each writing its own: 34 bindings in one level.
        let gates: Vec<Buf> = (0..17).map(|_| gpu.alloc(N * 4).unwrap()).collect();
        let pass = gpu.pass().unwrap();
        pass.concurrent(|| {
            for g in &gates {
                swiglu(&pass, g, &bufs[0], N);
            }
            Ok(())
        })
        .unwrap();
        let e = pass.finish().unwrap_err().to_string();
        assert!(e.contains("more than 32"), "{e}");
        // 16 such calls fit.
        let pass = gpu.pass().unwrap();
        pass.concurrent(|| {
            for g in &gates[..16] {
                swiglu(&pass, g, &bufs[0], N);
            }
            Ok(())
        })
        .unwrap();
        pass.finish().unwrap();
    }

    #[test]
    fn a_barrier_outside_a_section_does_nothing() {
        let gpu = Gpu::new().unwrap();
        let bufs = four(&gpu);
        let pass = gpu.pass().unwrap();
        assert!(pass.overlap);
        swiglu(&pass, &bufs[0], &bufs[1], N);
        pass.barrier();
        let outside = pass.barriers.get();
        pass.concurrent(|| {
            swiglu(&pass, &bufs[2], &bufs[1], N);
            pass.barrier();
            swiglu(&pass, &bufs[3], &bufs[2], N);
            Ok(())
        })
        .unwrap();
        let inside = pass.barriers.get();
        pass.finish().unwrap();
        assert_eq!((outside, inside), (0, 1));
    }

    #[test]
    fn buffers_are_hazard_tracked() {
        let gpu = Gpu::new().unwrap();
        let page = gpu.page_size();
        let layout = std::alloc::Layout::from_size_align(page, page).unwrap();
        // SAFETY: a non-zero layout; freed below, after the buffer.
        let memory = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }).unwrap();
        let made = gpu.alloc(64).unwrap();
        // SAFETY: the page outlives the buffer.
        let wrapped = unsafe { gpu.wrap(memory, page) }.unwrap();
        for buf in [&made, &wrapped] {
            assert_ne!(
                buf.raw.hazardTrackingMode(),
                MTLHazardTrackingMode::Untracked
            );
        }
        assert_eq!(
            wrapped.span(),
            (memory.as_ptr() as usize, memory.as_ptr() as usize + page)
        );
        assert_eq!(made.span().0, made.ptr() as usize);
        drop(wrapped);
        // SAFETY: the buffer on it is dropped.
        unsafe { std::alloc::dealloc(memory.as_ptr(), layout) };
    }

    #[test]
    fn memory_that_is_not_whole_pages_is_refused() {
        let gpu = Gpu::new().unwrap();
        let page = gpu.page_size();
        let layout = std::alloc::Layout::from_size_align(2 * page, page).unwrap();
        // SAFETY: a non-zero layout; freed below.
        let memory = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }).unwrap();
        // SAFETY: both ranges are inside the allocation, which outlives the (refused) buffers.
        unsafe {
            assert!(gpu.wrap(memory.add(8), page).is_err());
            assert!(gpu.wrap(memory, page + 8).is_err());
            assert!(gpu.wrap(memory, 0).is_err());
            let ok = gpu.wrap(memory, 2 * page).unwrap();
            assert_eq!(ok.ptr(), memory.as_ptr());
            drop(ok);
            std::alloc::dealloc(memory.as_ptr(), layout);
        }
    }

    /// What the kernels rely on, measured on this GPU: the integer half decoder is exact for
    /// all 65,536 patterns, the GPU's own half-to-float conversion agrees with it, and its
    /// float-to-half conversion rounds to nearest, ties to even, like the host's.
    #[test]
    fn half_floats_convert_on_the_gpu_as_they_do_on_the_host() {
        let gpu = Gpu::new().unwrap();
        const N: usize = 1 << 18;
        let input = gpu.alloc(N * 4).unwrap();
        let exact = gpu.alloc(65536 * 4).unwrap();
        let native = gpu.alloc(65536 * 4).unwrap();
        let halves = gpu.alloc(N * 2).unwrap();
        // SAFETY: fresh buffers, no kernel running.
        let floats = unsafe { input.view_mut::<f32>(N) };
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for (i, f) in floats.iter_mut().enumerate() {
            *f = if i < 65536 {
                // Every half value, and the points halfway to its neighbour (the ties).
                let h = f16_to_f32(i as u16);
                let next = f16_to_f32((i as u16).wrapping_add(1));
                if i % 2 == 0 || !h.is_finite() || !next.is_finite() {
                    h
                } else {
                    (f64::from(h) + f64::from(next)) as f32 / 2.0
                }
            } else {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let bits = (state >> 32) as u32;
                // Spread over the half range, with a share of arbitrary bit patterns.
                if i % 4 == 0 {
                    f32::from_bits(bits)
                } else {
                    (bits as f32 / u32::MAX as f32 - 0.5) * 2.0f32.powi((i % 40) as i32 - 24)
                }
            };
        }
        let pass = gpu.pass().unwrap();
        pass.run(
            Kernel::HalfSelftest,
            &(N as u32),
            &[(&input, 0), (&exact, 0), (&native, 0), (&halves, 0)],
            Grid::Threads(N, 1, 1),
        );
        pass.finish().unwrap();

        // SAFETY: the pass has finished.
        let (exact, native, halves) = unsafe {
            (
                exact.view::<u32>(65536),
                native.view::<u32>(65536),
                halves.view::<u16>(N),
            )
        };
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        for h in 0..=u16::MAX {
            let want = f16_to_f32(h);
            let (e, n) = (
                f32::from_bits(exact[h as usize]),
                f32::from_bits(native[h as usize]),
            );
            assert!(same(e, want), "integer decoder: half {h:#06x} gave {e:e}");
            assert!(
                same(n, want),
                "the GPU's conversion: half {h:#06x} gave {n:e}"
            );
        }
        let mut checked = 0;
        for (i, (&f, &got)) in floats.iter().zip(halves).enumerate() {
            if f.is_nan() {
                assert!(
                    f16_to_f32(got).is_nan(),
                    "element {i}: NaN became {got:#06x}"
                );
                continue;
            }
            assert_eq!(got, f32_to_f16(f), "element {i}: {f:e}");
            checked += 1;
        }
        assert!(checked > N * 9 / 10);
    }

    /// Pages of `len` bytes at `ptr` that are in memory (`mincore`).
    fn resident_pages(ptr: *mut u8, len: usize, page: usize) -> usize {
        let mut flags = vec![0 as libc::c_char; len.div_ceil(page)];
        // SAFETY: `ptr` is a live mapping of `len` bytes, and `flags` has a byte per page.
        let rc = unsafe { libc::mincore(ptr.cast(), len, flags.as_mut_ptr()) };
        assert_eq!(rc, 0, "mincore failed");
        flags.iter().filter(|&&f| f & 1 != 0).count()
    }

    /// The machine's wired memory in bytes, from `vm_stat`.
    fn wired_bytes() -> u64 {
        let out = std::process::Command::new("vm_stat")
            .output()
            .expect("vm_stat");
        let text = String::from_utf8_lossy(&out.stdout);
        let number = |key: &str| -> u64 {
            let line = text.lines().find(|l| l.contains(key)).expect(key);
            let digits: String = line
                .rsplit(':')
                .next()
                .unwrap()
                .chars()
                .filter(char::is_ascii_digit)
                .collect();
            digits.parse().unwrap()
        };
        let page = text
            .split("page size of ")
            .nth(1)
            .and_then(|r| r.split(' ').next())
            .and_then(|n| n.parse::<u64>().ok())
            .expect("page size");
        number("Pages wired down") * page
    }

    /// One case of [`residency_of_a_bound_file_buffer`]: a fresh 2 GiB file, written uncached,
    /// mapped and wrapped whole; a command buffer that binds it and reads its first `read`
    /// bytes 200 times (none: it is bound to a kernel that does not read it). Prints the
    /// file's pages in memory and the machine's wired memory at each step, as JSON lines.
    fn residency_case(gpu: &Gpu, dir: &std::path::Path, read: usize) {
        use std::io::Write;
        use std::os::fd::AsRawFd;
        const LEN: usize = 2 << 30;
        let path = dir.join(format!(
            "vortex-residency-{}-{read}.bin",
            std::process::id()
        ));
        {
            let mut file = std::fs::File::create(&path).unwrap();
            // SAFETY: a valid descriptor; F_NOCACHE takes an int.
            let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
            assert_eq!(rc, 0);
            let chunk: Vec<u8> = (0..8usize << 20).map(|i| (i % 251) as u8 | 1).collect();
            for _ in 0..LEN / chunk.len() {
                file.write_all(&chunk).unwrap();
            }
            file.sync_all().unwrap();
        }
        let file = std::fs::File::open(&path).unwrap();
        // SAFETY: a read-only shared mapping of a file of LEN bytes, unmapped below.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                LEN,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        let ptr = ptr.cast::<u8>();
        let page = gpu.page_size();
        let wired_at_start = wired_bytes();
        let report = |step: &str| {
            println!(
                "{{\"read_mib\": {}, \"step\": \"{step}\", \"file_mib_in_memory\": {}, \
                 \"wired_change_mib\": {}}}",
                read >> 20,
                (resident_pages(ptr, LEN, page) * page) >> 20,
                (wired_bytes() as i64 - wired_at_start as i64) >> 20
            );
        };
        report("mapped");
        // SAFETY: page-aligned, whole pages, mapped until the end of the case, never written.
        let big = unsafe { gpu.wrap(NonNull::new(ptr).unwrap(), LEN) }.unwrap();
        report("wrapped");
        let cols = 4096;
        let rows = (read / (cols * 4)).max(1);
        let (x, y) = (
            gpu.alloc(cols * 4).unwrap(),
            gpu.alloc(rows.max(16) * 4).unwrap(),
        );
        let (vectors, picks) = (gpu.alloc(16).unwrap(), gpu.alloc(16).unwrap());
        let pass = gpu.pass().unwrap();
        if read == 0 {
            // `swiglu` reads 16 floats of its two buffers; the file's buffer is set at the
            // next index, which the kernel declares no argument for: bound, never read.
            pass.run(
                Kernel::Swiglu,
                &16u32,
                &[(&x, 0), (&y, 0), (&big, 0)],
                Grid::Threads(16, 1, 1),
            );
        } else {
            let kernel = Kernel::GemvF32;
            let (group_rows, threads) =
                super::super::gemv_shape(cols, gpu.width(kernel), gpu.max_group(kernel));
            let params = super::super::GemvParams {
                weight_offset: 0,
                rows: rows as u32,
                cols: cols as u32,
                row_bytes: (cols * 4) as u32,
                tokens: 1,
                has_bias: 0,
                bias_offset: 0,
                group_rows: group_rows as u32,
                threads: threads as u32,
                expert_stride: 0,
                x_div: 1,
                indirect: 0,
            };
            for _ in 0..200 {
                pass.run(
                    kernel,
                    &params,
                    &[(&big, 0), (&x, 0), (&y, 0), (&vectors, 0), (&picks, 0)],
                    Grid::Shared(
                        threads,
                        super::super::gemv_shared_bytes(group_rows, cols),
                        rows.div_ceil(group_rows),
                        1,
                        1,
                    ),
                );
            }
        }
        let commands = pass.commands.borrow().clone();
        let encoder = pass.encoder.borrow().clone();
        encoder.endEncoding();
        let done = AtomicBool::new(false);
        let most_wired = std::thread::scope(|scope| {
            let sampler = scope.spawn(|| {
                let mut most = 0;
                while !done.load(Ordering::Relaxed) {
                    most = most.max(wired_bytes());
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                most
            });
            commands.commit();
            commands.waitUntilCompleted();
            done.store(true, Ordering::Relaxed);
            sampler.join().unwrap()
        });
        assert_ne!(commands.status(), MTLCommandBufferStatus::Error);
        println!(
            "{{\"read_mib\": {}, \"step\": \"while running\", \"most_wired_change_mib\": {}}}",
            read >> 20,
            (most_wired as i64 - wired_at_start as i64) >> 20
        );
        report("completed");
        drop((commands, encoder, pass));
        drop(big);
        report("buffer dropped");
        // SAFETY: the mapping made above, which no buffer wraps any more.
        unsafe { libc::munmap(ptr.cast(), LEN) };
        println!(
            "{{\"read_mib\": {}, \"step\": \"unmapped\", \"wired_change_mib\": {}}}",
            read >> 20,
            (wired_bytes() as i64 - wired_at_start as i64) >> 20
        );
        std::thread::sleep(std::time::Duration::from_secs(2));
        println!(
            "{{\"read_mib\": {}, \"step\": \"2 s after unmapping\", \"wired_change_mib\": {}}}",
            read >> 20,
            (wired_bytes() as i64 - wired_at_start as i64) >> 20
        );
        std::fs::remove_file(&path).unwrap();
    }

    /// Stage 8 part A: what macOS holds in memory for a GPU buffer that wraps a mapped file
    /// (as the model's files are wrapped), bound but not read, read in part, and read in half.
    /// The real Qwen4's run filled swap in stage 7 part E; this decides part D1.
    ///
    /// `VORTEX_RESIDENCY_DIR=<a directory with 2 GiB free>`: each case writes its own file
    /// there uncached (`F_NOCACHE`) and removes it.
    #[test]
    #[ignore = "writes 2 GiB files: needs VORTEX_RESIDENCY_DIR"]
    fn residency_of_a_bound_file_buffer() {
        let dir = std::env::var("VORTEX_RESIDENCY_DIR").expect("set VORTEX_RESIDENCY_DIR");
        let gpu = Gpu::new().unwrap();
        for read in [0, 64 << 20, 1 << 30] {
            residency_case(&gpu, std::path::Path::new(&dir), read);
        }
    }
}
