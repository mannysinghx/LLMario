//! Invariant 1 for a model with recurrent state (the tiny Qwen4): no allocation, on any thread,
//! while the engine serves more requests than it has state slots, greedy and sampled, in
//! chunks, each sequence taking a state slot and giving it back. The requests are made before
//! the counter is armed: a request brings its own memory.
//!
//! One test only, in a binary of its own: the counter is global.

mod rig;

use engine_core::EngineConfig;
use engine_scheduler::{FinishReason, GenerationRequest, Sampling, StreamEvent};
use rig::kit::Rng;
use rig::kit::qwen4::TOP_K;
use rig::{EngineRig, RigOpts, collect};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

static ARMED: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

struct Counting;

fn count() {
    if ARMED.load(Ordering::Relaxed) {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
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

const REQUESTS: usize = 7;

fn sampled(seed: u64) -> Sampling {
    Sampling {
        temperature: 0.9,
        top_p: 0.85,
        seed,
    }
}

#[test]
fn serving_a_recurrent_model_allocates_nothing() {
    let rig = EngineRig::new(RigOpts {
        cfg: EngineConfig {
            max_running: 3,
            admission_lookahead: 1,
            max_prefill_chunk: 20,
            max_batch_tokens: 48,
            max_batch_rows: 8,
            max_context: TOP_K,
            ..RigOpts::default().cfg
        },
        qwen4: true,
        ..RigOpts::default()
    });
    let mut rng = Rng::new(81);

    // Warm up, uncounted: every code path runs once.
    for sampling in [Sampling::GREEDY, sampled(1)] {
        let prompt = rng.tokens(30, rig.vocab);
        let (_, reason, _) = collect(&mut rig.submit(&prompt, 10, sampling));
        assert_eq!(reason, FinishReason::Length);
    }
    let before = rig.engine.metrics();

    let mut prompts = Vec::new();
    let mut requests = Vec::new();
    let mut streams = Vec::new();
    let mut outputs: Vec<Vec<u32>> = Vec::new();
    for i in 0..REQUESTS {
        let prompt = rng.tokens(3 + 9 * i, rig.vocab);
        let max = 25 + 3 * i as u32;
        let sampling = if i % 2 == 0 {
            Sampling::GREEDY
        } else {
            sampled(i as u64)
        };
        let (request, stream) = GenerationRequest::new(prompt.clone(), max, sampling).unwrap();
        prompts.push((prompt, max, sampling));
        requests.push(request);
        streams.push(stream);
        outputs.push(Vec::with_capacity(max as usize));
    }
    let mut reasons = [None; REQUESTS];

    ALLOCATIONS.store(0, Ordering::SeqCst);
    ARMED.store(true, Ordering::SeqCst);
    for request in requests.drain(..) {
        rig.engine.submit(request).expect("accepted");
    }
    let mut open = REQUESTS;
    let deadline = Instant::now() + Duration::from_secs(120);
    while open > 0 {
        for (i, stream) in streams.iter_mut().enumerate() {
            while let Some(event) = stream.try_next() {
                match event {
                    StreamEvent::Token(t) => outputs[i].push(t),
                    StreamEvent::Done { reason, .. } => {
                        reasons[i] = Some(reason);
                        open -= 1;
                    }
                }
            }
        }
        if Instant::now() > deadline {
            break;
        }
        std::thread::sleep(Duration::from_micros(100));
    }
    let after = rig.engine.metrics();
    ARMED.store(false, Ordering::SeqCst);
    let allocations = ALLOCATIONS.load(Ordering::SeqCst);

    assert_eq!(open, 0, "every request ended");
    let (s0, s1) = (before.scheduler, after.scheduler);
    assert_eq!(s1.completed - s0.completed, REQUESTS as u64);
    assert!(s1.prefill_tokens - s0.prefill_tokens > 150, "{s1:?}");
    assert!(s1.decode_tokens - s0.decode_tokens > 150, "{s1:?}");
    assert_eq!((s1.state_slots, s1.state_slots_used), (3, 0));
    assert_eq!(
        allocations, 0,
        "allocations while serving {REQUESTS} requests of a recurrent model on all threads"
    );

    for (i, (prompt, max, sampling)) in prompts.iter().enumerate() {
        let (want, why) = rig.reference(prompt, *max, *sampling);
        assert_eq!(outputs[i], want, "request {i}");
        assert_eq!(reasons[i], Some(why));
    }
    let report = rig.engine.shutdown().unwrap();
    assert!(report.is_clean(), "{report:?}");
}
