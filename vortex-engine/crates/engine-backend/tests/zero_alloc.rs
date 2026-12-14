//! Invariant 1 for the execution side: no allocation in the per-token loop.
//!
//! A counting global allocator is armed while a backend (the CPU reference, Metal on macOS, and
//! Vulkan where there is a device) and the real cache run what the decode loop runs: reserving slots, building a recycled batch, executing prefill chunks and
//! decode rows, committing, housekeeping, and conversations leaving and coming back through the
//! NVMe tier. One allocation anywhere fails the test.

mod common;

use common::*;
use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::{BackendOptions, ComputeBackend, KvDtype};
use engine_core::ModelArch;
use engine_kv::Tier0Store;
use engine_weights::Dtype;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

struct Counting;

fn count() {
    // `try_with`: the allocator also runs while a thread is being torn down.
    let _ = ARMED.try_with(|armed| {
        if armed.get() {
            let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        }
    });
}

// SAFETY: every call is forwarded unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded with the caller's guarantees.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded with the caller's guarantees.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: forwarded with the caller's guarantees.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded with the caller's guarantees.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn options(kv: KvDtype) -> BackendOptions {
    BackendOptions {
        block_tokens: 16,
        kv_dtype: kv,
        max_batch_tokens: 64,
        max_batch_rows: 4,
        max_context: 200,
        state_slots: 0,
    }
}

fn cpu(level: SimdLevel, dtype: Dtype, kv: KvDtype, threads: usize) -> u64 {
    cpu_arch(ModelArch::Qwen25, level, dtype, kv, threads)
}

fn cpu_arch(arch: ModelArch, level: SimdLevel, dtype: Dtype, kv: KvDtype, threads: usize) -> u64 {
    let model = write_gguf(&TinySpec::small(arch, dtype));
    let mut be =
        CpuBackend::with_threads(Arc::new(model.open()), options(kv), level, threads).unwrap();
    let block_bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(12, block_bytes).unwrap();
    let store = be.kv_store().unwrap();
    run(&mut be, store, 0, block_bytes, kv, &model)
}

#[cfg(target_os = "macos")]
fn metal(dtype: Dtype, kv: KvDtype) -> u64 {
    metal_model(TinySpec::for_dtype(ModelArch::Qwen25, dtype), kv)
}

#[cfg(target_os = "macos")]
fn metal_model(spec: TinySpec, kv: KvDtype) -> u64 {
    use engine_backend::metal::MetalBackend;
    let model = write_gguf(&spec);
    let mut be = MetalBackend::new(Arc::new(model.open()), options(kv)).unwrap();
    let block_bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(12, block_bytes).unwrap();
    let store = be.kv_store().unwrap();
    run(&mut be, store, 0, block_bytes, kv, &model)
}

fn vulkan(dtype: Dtype, kv: KvDtype) -> u64 {
    use engine_backend::vulkan::VulkanBackend;
    let model = write_gguf(&TinySpec::for_dtype(ModelArch::Qwen25, dtype));
    let mut be = VulkanBackend::new(Arc::new(model.open()), options(kv)).unwrap();
    let block_bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(12, block_bytes).unwrap();
    let store = be.kv_store().unwrap();
    // The pool is device memory, so the cache needs host memory between it and the NVMe tier.
    run(&mut be, store, 2, block_bytes, kv, &model)
}

/// The loop, on a backend whose pool of 12 slots exists. Returns the allocations it made.
fn run<S: Tier0Store>(
    be: &mut dyn ComputeBackend,
    store: S,
    tier1_slots: u32,
    block_bytes: usize,
    kv: KvDtype,
    model: &TinyModel,
) -> u64 {
    let opts = RigOpts {
        tier1_slots,
        ..RigOpts::default()
    };
    let mut rig = CacheRig::new(store, block_bytes, kv, &opts);

    // Everything the loop will need is made before the counter is armed.
    let mut rng = Rng::new(77);
    let prompts: Vec<Vec<u32>> = (0..3).map(|_| rng.tokens(70, model.spec.vocab)).collect();
    let stream: Vec<u32> = rng.tokens(400, model.spec.vocab);
    // Warm-up, unarmed: one conversation, so lazily initialised state (thread-locals of the
    // I/O threads' wake-ups, for example) exists.
    let (seq, matched) = rig.begin(&prompts[0]);
    rig.feed_prompt(be, seq, &prompts[0], matched, 32);
    rig.cache.release(seq).unwrap();
    rig.cache.wait_io().unwrap();

    ARMED.with(|a| a.set(true));
    let mut steps = 0u32;
    let mut next = 0usize;
    for round in 0..9 {
        // Two conversations at a time; each round starts them again, so from the second round
        // on they reuse blocks, and by then some of those have been to the NVMe tier.
        let (pa, pb) = (&prompts[round % 3], &prompts[(round + 1) % 3]);
        let (a, ma) = rig.begin(pa);
        let (b, mb) = rig.begin(pb);
        rig.feed_prompt(be, a, pa, ma, 24);
        rig.feed_prompt(be, b, pb, mb, 24);
        for _ in 0..12 {
            let (ta, tb) = ([stream[next]], [stream[next + 1]]);
            next = (next + 2) % 398;
            rig.step(
                be,
                &[
                    RigRow {
                        seq: a,
                        tokens: &ta,
                        decode: true,
                    },
                    RigRow {
                        seq: b,
                        tokens: &tb,
                        decode: true,
                    },
                ],
            )
            .unwrap();
            steps += 1;
        }
        rig.cache.release(a).unwrap();
        rig.cache.release(b).unwrap();
        rig.cache.maintain().unwrap();
        rig.cache.wait_io().unwrap();
    }
    ARMED.with(|a| a.set(false));

    let allocations = ALLOCATIONS.with(Cell::get);
    ALLOCATIONS.with(|n| n.set(0));
    let stats = rig.cache.stats();
    // The loop did what it claims to cover.
    assert_eq!(steps, 108);
    assert!(stats.prefix_hit_blocks >= 20, "{stats:?}");
    assert!(stats.spilled >= 4 && stats.restored >= 4, "{stats:?}");
    allocations
}

/// Qwen4 on the CPU (with `threads` threads) or, with `threads` 0, on Metal: its
/// hyper-connections, delta nets, n-gram embeddings and the state slots of two sequences,
/// prefilled in chunks and decoded together. The batches are built before the counter is
/// armed (the cache's rig has no state slots yet: stage 5), so this counts the backend. With
/// [`Qwen4Spec::sparse`] the attention is sparse from position 19 on.
fn qwen4(spec: common::qwen4::Qwen4Spec, threads: usize) -> u64 {
    use common::qwen4::{TOP_K, VOCAB, write_qwen4};
    let model = write_qwen4(&spec);
    let opts = BackendOptions {
        block_tokens: 16,
        kv_dtype: KvDtype::F16,
        max_batch_tokens: 64,
        max_batch_rows: 4,
        max_context: TOP_K as usize,
        state_slots: 2,
    };
    let weights = Arc::new(model.open());
    let mut be: Box<dyn ComputeBackend> = if threads == 0 {
        #[cfg(target_os = "macos")]
        {
            let mut be = engine_backend::metal::MetalBackend::new(weights, opts).unwrap();
            let block_bytes = be.kv_layout().block_bytes();
            be.alloc_kv_pool(16, block_bytes).unwrap();
            Box::new(be)
        }
        #[cfg(not(target_os = "macos"))]
        unreachable!("Metal is macOS's")
    } else {
        let mut be = CpuBackend::with_threads(weights, opts, SimdLevel::best(), threads).unwrap();
        let block_bytes = be.kv_layout().block_bytes();
        be.alloc_kv_pool(16, block_bytes).unwrap();
        Box::new(be)
    };

    let mut rng = Rng::new(31);
    let mut driver = Driver::new(16, 16);
    let mut a = Seq {
        state_slot: Some(0),
        ..Seq::default()
    };
    let mut b = Seq {
        state_slot: Some(1),
        ..Seq::default()
    };
    let mut batches = Vec::new();
    let (pa, pb) = (rng.tokens(40, VOCAB), rng.tokens(33, VOCAB));
    for (ca, cb) in pa.chunks(20).zip(pb.chunks(17)) {
        let mut work = [
            Work {
                seq: &mut a,
                tokens: ca,
                decode: false,
            },
            Work {
                seq: &mut b,
                tokens: cb,
                decode: false,
            },
        ];
        driver.build(&mut work);
        batches.push(driver.batch.clone());
    }
    for _ in 0..30 {
        let (ta, tb) = (rng.tokens(1, VOCAB), rng.tokens(1, VOCAB));
        let mut work = [
            Work {
                seq: &mut a,
                tokens: &ta,
                decode: true,
            },
            Work {
                seq: &mut b,
                tokens: &tb,
                decode: true,
            },
        ];
        driver.build(&mut work);
        batches.push(driver.batch.clone());
    }
    let mut out = engine_proto::ExecutionResult::with_capacity(4);
    // Warm-up, unarmed; the first batch then starts both slots afresh.
    be.execute_batch_into(&batches[0], &mut out).unwrap();
    ARMED.with(|a| a.set(true));
    for batch in &batches {
        be.execute_batch_into(batch, &mut out).unwrap();
    }
    ARMED.with(|a| a.set(false));
    assert_eq!(out.sampled_tokens.len(), 2);
    let allocations = ALLOCATIONS.with(Cell::get);
    ALLOCATIONS.with(|n| n.set(0));
    allocations
}

// One test for the backends every machine has, because the counter is per thread and the
// allocator is the whole binary's.
#[test]
fn the_decode_loop_allocates_nothing() {
    assert_eq!(cpu(SimdLevel::Scalar, Dtype::Q8_0, KvDtype::F16, 1), 0);
    assert_eq!(cpu(SimdLevel::best(), Dtype::F32, KvDtype::F32, 1), 0);
    // On several threads the counter sees the thread that runs the batch, which is the one
    // that shares the work out. The threads it shares it with are counted where the counter
    // is the whole process's: `engine-scheduler/tests/zero_alloc.rs`, whose backend has four.
    assert_eq!(cpu(SimdLevel::best(), Dtype::Q8_0, KvDtype::F16, 4), 0);
    // Head norms, wider queries and a mixture of experts allocate nothing either.
    for arch in [ModelArch::Qwen3, ModelArch::Qwen3Moe] {
        assert_eq!(
            cpu_arch(arch, SimdLevel::best(), Dtype::Q8_0, KvDtype::F16, 1),
            0,
            "{arch:?}"
        );
    }

    // Qwen4's blocks and state slots, on one thread and on four, and its sparse attention.
    use common::qwen4::Qwen4Spec;
    assert_eq!(qwen4(Qwen4Spec::joined(), 1), 0, "qwen4exp");
    assert_eq!(qwen4(Qwen4Spec::joined(), 4), 0, "qwen4exp, 4 threads");
    assert_eq!(qwen4(Qwen4Spec::sparse(), 1), 0, "qwen4exp, sparse");
    assert_eq!(
        qwen4(Qwen4Spec::sparse(), 4),
        0,
        "qwen4exp, sparse, 4 threads"
    );

    // On Metal the counter sees the Rust side of the loop: filling the shared buffers and
    // encoding the kernels. (What the Metal framework itself allocates for a command buffer
    // goes straight to the system allocator; invariant 1 is about this engine's code.)
    //
    // In a build with debug assertions the Objective-C bindings check the type signature of
    // every message they send, and that check allocates: a few allocations per kernel call,
    // none of them the engine's. So the count is asserted only without debug assertions, which
    // is how the engine is built to run; the local CI runs this test in a release build too.
    #[cfg(target_os = "macos")]
    {
        let check = |what: &str, allocations: u64| {
            if cfg!(debug_assertions) {
                println!(
                    "metal, {what}: {allocations} allocations, all in the bindings' debug checks"
                );
            } else {
                assert_eq!(allocations, 0, "metal, {what}");
            }
        };
        for (dtype, kv) in [
            (Dtype::Q8_0, KvDtype::F16),
            (Dtype::Q4_K, KvDtype::F32),
            (Dtype::Q5_K, KvDtype::F16),
        ] {
            check(&dtype.to_string(), metal(dtype, kv));
        }
        // Stage 7's blocks: head norms and wider queries, experts, and Qwen4's (sparse too).
        for arch in [ModelArch::Qwen3, ModelArch::Qwen3Moe] {
            check(
                &format!("{arch:?}"),
                metal_model(TinySpec::small(arch, Dtype::Q8_0), KvDtype::F16),
            );
        }
        check("qwen4exp", qwen4(Qwen4Spec::joined(), 0));
        check("qwen4exp, sparse", qwen4(Qwen4Spec::sparse(), 0));
    }
}

/// On Vulkan the counter sees the Rust side of the loop: writing the batch's inputs, recording
/// the command buffer (descriptor sets included, which is why they are allocated through the
/// function table and not the wrapper that returns a `Vec`), the block copies of the cache's
/// store, and reading the logits. What the driver allocates is the driver's.
#[test]
#[ignore = "needs a Vulkan device"]
fn the_vulkan_decode_loop_allocates_nothing() {
    for (dtype, kv) in [(Dtype::Q8_0, KvDtype::F16), (Dtype::Q4_K, KvDtype::F32)] {
        assert_eq!(vulkan(dtype, kv), 0, "vulkan, {dtype}");
    }
}
