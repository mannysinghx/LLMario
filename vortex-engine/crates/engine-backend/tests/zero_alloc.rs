//! Invariant 1 for the execution side: no allocation in the per-token loop.
//!
//! A counting global allocator is armed while the CPU backend and the real cache run what the
//! decode loop runs: reserving slots, building a recycled batch, executing prefill chunks and
//! decode rows, committing, housekeeping, and conversations leaving and coming back through the
//! NVMe tier. One allocation anywhere fails the test.

mod common;

use common::*;
use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::{BackendOptions, ComputeBackend, KvDtype};
use engine_core::ModelArch;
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

fn run(level: SimdLevel, dtype: Dtype, kv: KvDtype) {
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, dtype));
    let weights = Arc::new(model.open());
    let opts = BackendOptions {
        block_tokens: 16,
        kv_dtype: kv,
        max_batch_tokens: 64,
        max_batch_rows: 4,
        max_context: 200,
    };
    let mut be = CpuBackend::with_simd(weights, opts, level).unwrap();
    let block_bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(12, block_bytes).unwrap();
    let mut rig = CacheRig::new(be.kv_store().unwrap(), block_bytes, kv, &RigOpts::default());

    // Everything the loop will need is made before the counter is armed.
    let mut rng = Rng::new(77);
    let prompts: Vec<Vec<u32>> = (0..3).map(|_| rng.tokens(70, model.spec.vocab)).collect();
    let stream: Vec<u32> = rng.tokens(400, model.spec.vocab);
    // Warm-up, unarmed: one conversation, so lazily initialised state (thread-locals of the
    // I/O threads' wake-ups, for example) exists.
    let (seq, matched) = rig.begin(&prompts[0]);
    rig.feed_prompt(&mut be, seq, &prompts[0], matched, 32);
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
        rig.feed_prompt(&mut be, a, pa, ma, 24);
        rig.feed_prompt(&mut be, b, pb, mb, 24);
        for _ in 0..12 {
            let (ta, tb) = ([stream[next]], [stream[next + 1]]);
            next = (next + 2) % 398;
            rig.step(
                &mut be,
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
    let stats = rig.cache.stats();
    assert_eq!(
        allocations, 0,
        "{allocations} allocations in {steps} decode steps"
    );
    // The loop did what it claims to cover.
    assert_eq!(steps, 108);
    assert!(stats.prefix_hit_blocks >= 20, "{stats:?}");
    assert!(stats.spilled >= 4 && stats.restored >= 4, "{stats:?}");
    ALLOCATIONS.with(|n| n.set(0));
}

#[test]
fn the_decode_loop_allocates_nothing() {
    run(SimdLevel::Scalar, Dtype::Q8_0, KvDtype::F16);
    run(SimdLevel::best(), Dtype::F32, KvDtype::F32);
}
