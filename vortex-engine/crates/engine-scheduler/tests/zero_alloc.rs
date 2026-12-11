//! Invariant 1 for the whole engine: no allocation while requests are served.
//!
//! A counting global allocator, armed for **every thread of the process**, watches the engine
//! take requests, read their shared prompt back from NVMe, prefill in chunks, decode with
//! greedy and sampled rows, draft and roll back speculative rows, deliver tokens and end the
//! requests. The control thread, the
//! execution thread, the cache's I/O threads and the reader are all counted. The requests
//! themselves (their token buffers and streams) are made before the counter is armed: a request
//! brings its own memory.
//!
//! One test only: the counter is global.

mod rig;

use engine_core::{EngineConfig, SpeculationConfig, Watermarks};
use engine_scheduler::{FinishReason, GenerationRequest, Sampling, StreamEvent};
use rig::kit::Rng;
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

const B: usize = 16;
const REQUESTS: usize = 8;

#[test]
fn serving_requests_allocates_nothing() {
    let rig = EngineRig::new(RigOpts {
        cfg: EngineConfig {
            max_running: 4,
            admission_lookahead: 2,
            max_prefill_chunk: 24,
            max_batch_tokens: 64,
            max_batch_rows: 8,
            speculation: SpeculationConfig {
                enabled: true,
                ngram: 2,
                max_draft: 4,
                min_acceptance_pct: 50,
            },
            // Whatever is cached is written out and leaves RAM, so the shared prompt has to
            // come back from the file.
            watermarks: Watermarks {
                low_pct: 1,
                high_pct: 2,
                critical_pct: 95,
            },
            ..RigOpts::default().cfg
        },
        tier0_slots: 64,
        nvme_slots: 64,
        ..RigOpts::default()
    });
    let mut rng = Rng::new(77);
    let system = rng.tokens(6 * B, rig.vocab);

    // Warm up, uncounted: every code path runs once (lazily made locks and thread-locals), and
    // the shared prompt ends up in the cache file.
    for sampling in [Sampling::GREEDY, sampled(1)] {
        let mut prompt = system.clone();
        prompt.extend(rng.tokens(7, rig.vocab));
        let (_, reason, _) = collect(&mut rig.submit(&prompt, 20, sampling));
        assert_eq!(reason, FinishReason::Length);
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    while rig.engine.metrics().usage.cached[2] < 6 || rig.engine.metrics().usage.io_pending > 0 {
        assert!(Instant::now() < deadline, "{:?}", rig.engine.metrics());
        std::thread::sleep(Duration::from_millis(1));
    }
    let before = rig.engine.metrics();
    assert_eq!(
        before.usage.cached[0], 0,
        "nothing cached is left in RAM: {before:?}"
    );

    // The requests, made before the counter is armed.
    let mut prompts = Vec::new();
    let mut requests = Vec::new();
    let mut streams = Vec::new();
    let mut outputs: Vec<Vec<u32>> = Vec::new();
    for i in 0..REQUESTS {
        let mut prompt = if i % 4 == 3 {
            Vec::new()
        } else {
            system.clone()
        };
        // Text that repeats, so that drafts are made.
        let phrase = rng.tokens(3 + i % 3, rig.vocab);
        prompt.extend(phrase.iter().cycle().take(5 + 6 * i));
        let max = 40 + 5 * i as u32;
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
    // A snapshot is a copy made under the lock: also part of what must not allocate.
    let after = rig.engine.metrics();
    ARMED.store(false, Ordering::SeqCst);
    let allocations = ALLOCATIONS.load(Ordering::SeqCst);

    assert_eq!(open, 0, "every request ended");
    // The counted stretch did the work it was meant to.
    let (s0, s1) = (before.scheduler, after.scheduler);
    assert_eq!(s1.completed - s0.completed, REQUESTS as u64);
    assert!(s1.batches - s0.batches > 50, "{s1:?}");
    assert!(s1.prefill_tokens - s0.prefill_tokens > 100, "{s1:?}");
    assert!(s1.decode_tokens - s0.decode_tokens > 400, "{s1:?}");
    assert!(s1.begun_ahead > s0.begun_ahead, "{s1:?}");
    assert!(
        after.kv.restored - before.kv.restored >= 6,
        "{:?}",
        after.kv
    );
    assert!(after.kv.spilled > before.kv.spilled, "{:?}", after.kv);
    assert!(s1.drafted_tokens - s0.drafted_tokens > 20, "{s1:?}");
    assert!(
        s1.accepted_draft_tokens > s0.accepted_draft_tokens,
        "{s1:?}"
    );
    assert!(
        after.kv.rolled_back - before.kv.rolled_back > 10,
        "{:?}",
        after.kv
    );
    assert!(
        after.kv.blocks_sealed - before.kv.blocks_sealed > 20,
        "{:?}",
        after.kv
    );
    assert_eq!(
        allocations, 0,
        "allocations while serving {REQUESTS} requests on all threads"
    );

    // And what was served is right.
    for (i, (prompt, max, sampling)) in prompts.iter().enumerate() {
        let (want, why) = rig.reference(prompt, *max, *sampling);
        assert_eq!(outputs[i], want, "request {i}");
        assert_eq!(reasons[i], Some(why));
    }
    let report = rig.engine.shutdown().unwrap();
    assert!(report.is_clean(), "{report:?}");
}

fn sampled(seed: u64) -> Sampling {
    Sampling {
        temperature: 0.9,
        top_p: 0.85,
        seed,
    }
}
