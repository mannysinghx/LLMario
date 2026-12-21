//! The engine as it runs: a control thread, an execution thread and the rings between them.

mod rig;

use engine_backend::{BufferHandle, ComputeBackend, FenceId};
use engine_core::{EngineConfig, EngineError, Result};
use engine_proto::{ExecutionBatch, ExecutionResult};
use engine_scheduler::{Failure, FinishReason, GenerationRequest, Sampling, StreamEvent};
use rig::kit::Rng;
use rig::{EngineRig, RigOpts, collect};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

const B: usize = 16;

fn warm(seed: u64) -> Sampling {
    Sampling {
        temperature: 0.8,
        top_p: 0.9,
        seed,
    }
}

/// Twelve requests from four threads, greedy and sampled, some sharing a prompt: each gets
/// exactly what the model gives that request alone, and the engine shuts down clean.
#[test]
fn requests_from_several_threads_get_the_reference_output() {
    let rig = EngineRig::new(RigOpts::default());
    assert!(rig.engine.is_running());
    assert_eq!(rig.engine.backend(), "cpu");
    assert_eq!(rig.engine.max_context(), 256);
    let system = Rng::new(40).tokens(4 * B, rig.vocab);
    std::thread::scope(|scope| {
        for t in 0..4u64 {
            let (rig, system) = (&rig, &system);
            scope.spawn(move || {
                let mut rng = Rng::new(100 + t);
                for i in 0..3u64 {
                    let mut prompt = if i == 1 { system.clone() } else { Vec::new() };
                    let own = 1 + rng.below(50) as usize;
                    prompt.extend(rng.tokens(own, rig.vocab));
                    let max = 5 + rng.below(30) as u32;
                    let sampling = if i == 2 {
                        Sampling::GREEDY
                    } else {
                        warm(t * 10 + i)
                    };
                    let mut stream = rig.submit(&prompt, max, sampling);
                    let (tokens, reason, usage) = collect(&mut stream);
                    let (want, why) = rig.reference(&prompt, max, sampling);
                    assert_eq!(tokens, want, "thread {t}, request {i}");
                    assert_eq!(reason, why);
                    assert_eq!(usage.prompt_tokens as usize, prompt.len());
                    assert_eq!(usage.completion_tokens as usize, want.len());
                }
            });
        }
    });
    let metrics = rig.engine.metrics();
    assert_eq!(metrics.scheduler.submitted, 12);
    assert_eq!(metrics.scheduler.completed, 12);
    assert_eq!(metrics.live, 0);
    assert!(metrics.execute_us > 0);
    // The four requests with the system prompt: at least the later ones found it cached.
    assert!(metrics.kv.prefix_hit_blocks >= 4, "{:?}", metrics.kv);

    assert!(rig.cache_file().exists());
    let report = rig.engine.shutdown().expect("the first shutdown");
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(report.metrics.scheduler.completed, 12);
    assert_eq!(report.metrics.usage.sequences, 0);
    assert!(!rig.cache_file().exists(), "the cache file is removed");
    assert!(!rig.engine.is_running());
    assert!(
        rig.engine.shutdown().is_none(),
        "a second shutdown has nothing to do"
    );
    let (request, _stream) = GenerationRequest::new(vec![1, 2], 4, Sampling::GREEDY).unwrap();
    let err = rig.engine.submit(request).unwrap_err();
    assert!(err.to_string().contains("stopped"), "{err}");
}

/// A sampled request gives the same tokens alone and in company, and other tokens with another
/// seed.
#[test]
fn sampled_output_depends_on_the_seed_and_on_nothing_else() {
    let rig = EngineRig::new(RigOpts::default());
    let mut rng = Rng::new(41);
    let prompt = rng.tokens(37, rig.vocab);
    let alone = collect(&mut rig.submit(&prompt, 40, warm(5))).0;
    assert_eq!(alone, rig.reference(&prompt, 40, warm(5)).0);

    let mut others: Vec<_> = (0..5)
        .map(|i| {
            let p = rng.tokens(10 + 20 * i, rig.vocab);
            rig.submit(&p, 60, warm(100 + i as u64))
        })
        .collect();
    let mut again = rig.submit(&prompt, 40, warm(5));
    let mut other_seed = rig.submit(&prompt, 40, warm(6));
    let mut greedy = rig.submit(&prompt, 40, Sampling::GREEDY);
    assert_eq!(collect(&mut again).0, alone);
    let other_seed = collect(&mut other_seed).0;
    let greedy = collect(&mut greedy).0;
    assert_ne!(other_seed, alone, "another seed, another text");
    assert_ne!(greedy, alone, "sampling is not the greedy choice");
    assert_eq!(greedy, rig.reference(&prompt, 40, Sampling::GREEDY).0);
    for stream in &mut others {
        assert!(matches!(collect(stream).1, FinishReason::Length));
    }
    assert!(rig.engine.shutdown().unwrap().is_clean());
}

/// The waker a request carries is called when tokens are ready and when the request ends, so a
/// reader can sleep instead of polling.
#[test]
fn a_reader_is_woken_for_tokens_and_for_the_end() {
    let rig = EngineRig::new(RigOpts::default());
    let wakes = Arc::new(AtomicU32::new(0));
    let reader = std::thread::current();
    let (request, mut stream) =
        GenerationRequest::new(vec![3, 1, 4, 1, 5], 12, Sampling::GREEDY).unwrap();
    let counter = wakes.clone();
    let request = request.with_waker(Arc::new(move || {
        counter.fetch_add(1, Ordering::Relaxed);
        reader.unpark();
    }));
    rig.engine.submit(request).unwrap();
    // No polling: park until woken.
    let mut tokens = 0;
    let deadline = Instant::now() + Duration::from_secs(60);
    let reason = loop {
        match stream.try_next() {
            Some(StreamEvent::Token(_)) => tokens += 1,
            Some(StreamEvent::Done { reason, .. }) => break reason,
            None => {
                assert!(Instant::now() < deadline, "never woken");
                std::thread::park_timeout(Duration::from_secs(5));
            }
        }
    };
    assert_eq!((tokens, reason), (12, FinishReason::Length));
    // One wake per batch that produced a token, and one for the end.
    let wakes = wakes.load(Ordering::Relaxed);
    assert!((12..=13).contains(&wakes), "{wakes}");
    assert!(rig.engine.shutdown().unwrap().is_clean());
}

fn small_engine() -> RigOpts {
    RigOpts {
        cfg: EngineConfig {
            max_running: 1,
            admission_lookahead: 0,
            max_queued: 2,
            ..RigOpts::default().cfg
        },
        ..RigOpts::default()
    }
}

/// With one running sequence and a queue of two, the engine holds one running request, two
/// waiting in the scheduler and two waiting to be taken; the next is refused. Shutting down
/// ends all of them.
#[test]
fn a_full_queue_refuses_and_shutdown_ends_everything() {
    let rig = EngineRig::new(small_engine());
    let mut rng = Rng::new(42);
    let mut streams = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    // Long requests: none finishes during the test.
    while streams.len() < 5 {
        let prompt = rng.tokens(20, rig.vocab);
        let (request, stream) = GenerationRequest::new(prompt, 230, Sampling::GREEDY).unwrap();
        match rig.engine.submit(request) {
            Ok(()) => streams.push(stream),
            // The control thread has not taken the earlier ones yet.
            Err(EngineError::KvExhausted { tier, .. }) => {
                assert_eq!(tier, "request queue");
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_micros(200));
            }
            Err(e) => panic!("{e}"),
        }
    }
    let (request, mut refused) = GenerationRequest::new(vec![1, 2], 4, Sampling::GREEDY).unwrap();
    let err = rig.engine.submit(request).unwrap_err();
    assert!(matches!(err, EngineError::KvExhausted { .. }), "{err}");
    assert!(refused.try_next().is_none());
    assert!(refused.is_abandoned(), "a refused request's stream is dead");

    // Requests that could never run are refused whatever the queue holds.
    let (request, _s) = GenerationRequest::new(vec![1; 256], 4, Sampling::GREEDY).unwrap();
    assert!(matches!(
        rig.engine.submit(request).unwrap_err(),
        EngineError::Config(_)
    ));
    let (request, _s) = GenerationRequest::new(vec![80], 4, Sampling::GREEDY).unwrap();
    assert!(matches!(
        rig.engine.submit(request).unwrap_err(),
        EngineError::Protocol(_)
    ));

    // Let the first produce something, then stop.
    let first = loop {
        if let Some(event) = streams[0].try_next() {
            break event;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_micros(200));
    };
    assert!(matches!(first, StreamEvent::Token(_)));
    let report = rig.engine.shutdown().unwrap();
    assert!(report.is_clean(), "{report:?}");
    for stream in &mut streams {
        let (_, reason, _) = collect(stream);
        assert_eq!(reason, FinishReason::Failed(Failure::Shutdown));
    }
    assert_eq!(
        report.metrics.scheduler.failed, 3,
        "the three the scheduler held"
    );
    assert!(!rig.cache_file().exists());
}

#[test]
fn cancelling_frees_the_running_slot() {
    let rig = EngineRig::new(small_engine());
    let mut rng = Rng::new(43);
    let long = rng.tokens(20, rig.vocab);
    let short = rng.tokens(9, rig.vocab);
    let mut a = rig.submit(&long, 230, Sampling::GREEDY);
    let mut b = rig.submit(&short, 6, Sampling::GREEDY);
    // The second cannot run until the first is out of the way.
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut seen = 0;
    while seen < 10 {
        if a.try_next().is_some() {
            seen += 1;
        }
        assert!(Instant::now() < deadline);
    }
    assert!(b.try_next().is_none());
    a.cancel();
    let (_, reason, _) = collect(&mut a);
    assert_eq!(reason, FinishReason::Cancelled);
    let (tokens, reason, _) = collect(&mut b);
    assert_eq!(reason, FinishReason::Length);
    assert_eq!(tokens, rig.reference(&short, 6, Sampling::GREEDY).0);
    let report = rig.engine.shutdown().unwrap();
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(report.metrics.scheduler.cancelled, 1);
}

/// A CPU backend that fails, or panics, on its `n`th batch.
struct Faulty {
    inner: Box<dyn ComputeBackend>,
    batches: u32,
    fail_at: u32,
    panic: bool,
}

impl ComputeBackend for Faulty {
    fn name(&self) -> &'static str {
        "faulty"
    }
    fn alloc_kv_pool(&mut self, num_blocks: usize, block_bytes: usize) -> Result<BufferHandle> {
        self.inner.alloc_kv_pool(num_blocks, block_bytes)
    }
    unsafe fn copy_kv_block_async(&self, src: *const u8, slot: u32, len: usize) -> Result<FenceId> {
        // SAFETY: forwarded with the caller's guarantees.
        unsafe { self.inner.copy_kv_block_async(src, slot, len) }
    }
    unsafe fn read_kv_block_async(&self, slot: u32, dst: *mut u8, len: usize) -> Result<FenceId> {
        // SAFETY: forwarded with the caller's guarantees.
        unsafe { self.inner.read_kv_block_async(slot, dst, len) }
    }
    fn poll_fence(&self, fence: FenceId) -> bool {
        self.inner.poll_fence(fence)
    }
    fn copy_kv_slot(&mut self, src: u32, dst: u32) -> Result<()> {
        self.inner.copy_kv_slot(src, dst)
    }
    fn execute_batch_into(
        &mut self,
        batch: &ExecutionBatch,
        out: &mut ExecutionResult,
    ) -> Result<()> {
        self.batches += 1;
        if self.batches == self.fail_at {
            assert!(!self.panic, "the backend was made to panic");
            return Err(EngineError::Backend {
                backend: "faulty",
                reason: "this batch was made to fail".to_owned(),
            });
        }
        self.inner.execute_batch_into(batch, out)
    }
    fn logits(&self, row: usize) -> Option<&[f32]> {
        self.inner.logits(row)
    }
}

fn faulty(fail_at: u32, panic: bool) -> EngineRig {
    EngineRig::with_backend(RigOpts::default(), move |inner| {
        Box::new(Faulty {
            inner,
            batches: 0,
            fail_at,
            panic,
        })
    })
}

/// A batch the backend refuses fails the requests in it. The engine keeps serving.
#[test]
fn a_failed_batch_fails_its_requests_and_the_engine_goes_on() {
    let rig = faulty(4, false);
    let mut rng = Rng::new(44);
    let prompt = rng.tokens(12, rig.vocab);
    let mut hit = rig.submit(&prompt, 50, Sampling::GREEDY);
    let (tokens, reason, usage) = collect(&mut hit);
    assert_eq!(reason, FinishReason::Failed(Failure::Engine));
    // Batches one to three each produced a token.
    assert_eq!((tokens.len(), usage.completion_tokens), (3, 3));
    assert!(rig.engine.is_running());

    let mut after = rig.submit(&prompt, 8, warm(1));
    let (tokens, reason, _) = collect(&mut after);
    assert_eq!(reason, FinishReason::Length);
    assert_eq!(tokens, rig.reference(&prompt, 8, warm(1)).0);
    let metrics = rig.engine.metrics();
    assert_eq!(metrics.scheduler.failed_batches, 1);
    assert_eq!(
        (metrics.scheduler.failed, metrics.scheduler.completed),
        (1, 1)
    );
    assert!(rig.engine.shutdown().unwrap().is_clean());
}

/// If the execution thread dies, the engine notices, ends every request and refuses new ones.
/// Nothing hangs.
#[test]
fn a_dead_execution_thread_stops_the_engine() {
    let rig = faulty(3, true);
    let mut rng = Rng::new(45);
    let mut streams: Vec<_> = (0..3)
        .map(|_| rig.submit(&rng.tokens(15, rig.vocab), 50, Sampling::GREEDY))
        .collect();
    for stream in &mut streams {
        let (_, reason, _) = collect(stream);
        assert_eq!(reason, FinishReason::Failed(Failure::Shutdown));
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while rig.engine.is_running() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    let (request, _s) = GenerationRequest::new(vec![1, 2], 4, Sampling::GREEDY).unwrap();
    assert!(rig.engine.submit(request).is_err());
    let report = rig.engine.shutdown().unwrap();
    assert!(!report.is_clean());
    assert!(!report.execution_thread_joined);
    assert!(
        report
            .fault
            .as_deref()
            .unwrap()
            .contains("execution thread"),
        "{report:?}"
    );
    // Even so, no block was leaked and the cache file is gone.
    assert_eq!(report.leak, None);
    assert!(!rig.cache_file().exists());
}
