//! The running engine: a control thread and an execution thread.
//!
//! ```text
//!  callers ──requests──▶ control thread ══ jobs ══▶ execution thread
//!  (any thread)          Scheduler, KV cache        backend, sampler
//!                               ◀══ results ══
//! ```
//!
//! The **control thread** owns the [`Scheduler`] and with it the KV cache. The **execution
//! thread** owns the backend. Between them are two lock-free single-producer rings carrying
//! [`Job`]s by value: a batch goes one way and comes back with its tokens. While a batch is
//! being computed the control thread keeps working: it takes new requests, collects NVMe
//! completions and begins waiting sequences, so their blocks are read back during compute.
//!
//! A thread with nothing to do parks, and is unparked by whoever gives it work. Nothing in the
//! loop of either thread allocates once requests are running (`tests/zero_alloc.rs`).
//!
//! One lock exists: the metrics snapshot, written by the control thread once per batch and
//! read by [`EngineHandle::metrics`]. The execution thread never takes it.

use crate::request::{Failure, GenerationRequest};
use crate::sampler::Sampler;
use crate::scheduler::{Job, Scheduler, SchedulerStats};
use crossbeam_channel::{Receiver, Sender, TryRecvError, TrySendError};
use engine_backend::ComputeBackend;
use engine_core::{EngineConfig, EngineError, Result};
use engine_kv::{KvStats, KvUsage, Tier0Store};
use engine_proto::spsc::{self, Consumer, Producer};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle, Thread};
use std::time::Duration;

/// How long a thread sleeps when the only thing it waits for cannot wake it: an NVMe transfer.
const IO_NAP: Duration = Duration::from_micros(200);
/// How often the control thread checks that the execution thread is still alive.
const WATCHDOG: Duration = Duration::from_millis(100);

/// A snapshot of the engine's counters, as of the last batch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineMetrics {
    pub scheduler: SchedulerStats,
    pub kv: KvStats,
    pub usage: KvUsage,
    /// Requests not yet finished.
    pub live: u32,
    /// Of those, the ones waiting to be begun.
    pub queued: u32,
    /// Time the backend spent computing batches, in microseconds.
    pub execute_us: u64,
}

/// What [`EngineHandle::shutdown`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShutdownReport {
    pub metrics: EngineMetrics,
    /// Why the engine stopped by itself, if it did.
    pub fault: Option<String>,
    /// A block that was still held or cached after every request had ended and the cache had
    /// been emptied. `None` is the only good value.
    pub leak: Option<String>,
    /// An NVMe transfer failed while the cache was being emptied.
    pub io_error: Option<String>,
    /// The execution thread ended normally.
    pub execution_thread_joined: bool,
}

impl ShutdownReport {
    /// Both threads ended normally and the cache held nothing.
    pub fn is_clean(&self) -> bool {
        self.fault.is_none()
            && self.leak.is_none()
            && self.io_error.is_none()
            && self.execution_thread_joined
    }
}

struct Shared {
    stop: AtomicBool,
    alive: AtomicBool,
    metrics: Mutex<EngineMetrics>,
}

/// The engine. See [`Engine::start`].
pub struct Engine;

/// A running engine. Requests can be submitted from any thread.
pub struct EngineHandle {
    requests: Sender<GenerationRequest>,
    shared: Arc<Shared>,
    control: Mutex<Option<JoinHandle<ShutdownReport>>>,
    control_thread: Thread,
    max_context: usize,
    vocab: u32,
    backend: &'static str,
}

fn engine_error(reason: impl Into<String>) -> EngineError {
    EngineError::Backend {
        backend: "engine",
        reason: reason.into(),
    }
}

impl Engine {
    /// Starts the two threads. `scheduler` holds the KV cache, which must sit on `backend`'s
    /// pool (the cache was built from the backend's `kv_store()`), and `backend` must accept
    /// the batches `cfg` allows.
    pub fn start<T: Tier0Store + 'static>(
        cfg: &EngineConfig,
        scheduler: Scheduler<T>,
        backend: Box<dyn ComputeBackend>,
    ) -> Result<EngineHandle> {
        cfg.validate()?;
        let (requests, incoming) = crossbeam_channel::bounded(cfg.max_queued as usize);
        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            alive: AtomicBool::new(true),
            metrics: Mutex::new(EngineMetrics::default()),
        });
        let (max_context, vocab) = (cfg.max_context as usize, scheduler.vocab());
        let backend_name = backend.name();
        let job = Job::new(cfg);
        let (started, ready) = crossbeam_channel::bounded::<Result<()>>(1);
        let control = {
            let shared = shared.clone();
            thread::Builder::new()
                .name("vortex-control".to_owned())
                .spawn(move || {
                    let exec = match spawn_execution(backend, vocab as usize) {
                        Ok(exec) => exec,
                        Err(e) => {
                            shared.alive.store(false, Ordering::Release);
                            let _ = started.send(Err(e));
                            return ShutdownReport {
                                metrics: EngineMetrics::default(),
                                fault: Some("the execution thread could not be started".into()),
                                leak: None,
                                io_error: None,
                                execution_thread_joined: false,
                            };
                        }
                    };
                    let _ = started.send(Ok(()));
                    drop(started);
                    Control {
                        scheduler,
                        incoming,
                        shared,
                        exec,
                        home: Some(job),
                        execute_us: 0,
                    }
                    .run()
                })
                .map_err(|e| engine_error(format!("cannot start the control thread: {e}")))?
        };
        match ready.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let _ = control.join();
                return Err(e);
            }
            Err(_) => {
                let _ = control.join();
                return Err(engine_error("the control thread ended while starting"));
            }
        }
        Ok(EngineHandle {
            requests,
            shared,
            control_thread: control.thread().clone(),
            control: Mutex::new(Some(control)),
            max_context,
            vocab,
            backend: backend_name,
        })
    }
}

impl EngineHandle {
    /// Hands a request to the engine. An error means it was not taken: the prompt does not fit
    /// the context or names a token the model does not have, the queue is full
    /// ([`EngineError::KvExhausted`], with the tier "request queue"), or the engine has stopped.
    ///
    /// Up to `max_queued` requests wait here to be taken by the control thread, which itself
    /// holds up to `max_queued` waiting requests beyond the ones it has begun.
    pub fn submit(&self, request: GenerationRequest) -> Result<()> {
        let prompt = request.prompt();
        if prompt.len() >= self.max_context {
            return Err(EngineError::Config(format!(
                "a prompt of {} tokens leaves no room for output in a context of {}",
                prompt.len(),
                self.max_context
            )));
        }
        if let Some(id) = prompt.iter().find(|&&id| id >= self.vocab) {
            return Err(EngineError::Protocol(format!(
                "the prompt holds token id {id}, the vocabulary has {} entries",
                self.vocab
            )));
        }
        if !self.shared.alive.load(Ordering::Acquire) {
            return Err(engine_error("the engine has stopped"));
        }
        match self.requests.try_send(request) {
            Ok(()) => {
                self.control_thread.unpark();
                Ok(())
            }
            Err(TrySendError::Full(_)) => Err(EngineError::KvExhausted {
                tier: "request queue",
                needed: 1,
                free: 0,
            }),
            Err(TrySendError::Disconnected(_)) => Err(engine_error("the engine has stopped")),
        }
    }

    /// The counters as of the last batch.
    pub fn metrics(&self) -> EngineMetrics {
        *self
            .shared
            .metrics
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the engine still takes requests.
    pub fn is_running(&self) -> bool {
        self.shared.alive.load(Ordering::Acquire)
    }

    /// The name of the backend that computes.
    pub fn backend(&self) -> &'static str {
        self.backend
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    /// Stops the engine: the batch being computed is finished, every request still running or
    /// waiting ends with [`Failure::Shutdown`], both threads are joined, and the cache is
    /// emptied and checked for leaks. Returns `None` if the engine was already shut down.
    pub fn shutdown(&self) -> Option<ShutdownReport> {
        let control = self
            .control
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()?;
        self.shared.stop.store(true, Ordering::Release);
        self.control_thread.unpark();
        match control.join() {
            Ok(report) => Some(report),
            Err(_) => Some(ShutdownReport {
                metrics: self.metrics(),
                fault: Some("the control thread panicked".to_owned()),
                leak: None,
                io_error: None,
                execution_thread_joined: false,
            }),
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        if let Some(report) = self.shutdown() {
            if !report.is_clean() {
                tracing::error!("the engine did not shut down cleanly: {report:?}");
            }
        }
    }
}

/// The control thread's side of the execution thread.
struct Execution {
    jobs: Producer<Job>,
    results: Consumer<Job>,
    thread: JoinHandle<Box<dyn ComputeBackend>>,
}

fn spawn_execution(mut backend: Box<dyn ComputeBackend>, vocab: usize) -> Result<Execution> {
    // One job exists, so each ring holds at most one.
    let (jobs, mut todo) = spsc::channel::<Job>(2)?;
    let (mut done, results) = spsc::channel::<Job>(2)?;
    let control = thread::current();
    let thread = thread::Builder::new()
        .name("vortex-exec".to_owned())
        .spawn(move || {
            let mut sampler = Sampler::new(vocab);
            loop {
                let Some(mut job) = todo.pop() else {
                    if todo.is_closed() {
                        break;
                    }
                    thread::park();
                    continue;
                };
                execute(backend.as_mut(), &mut sampler, &mut job);
                if done.push(job).is_err() {
                    // The control thread is gone, and with it everyone who wanted the result.
                    break;
                }
                control.unpark();
            }
            backend
        })
        .map_err(|e| engine_error(format!("cannot start the execution thread: {e}")))?;
    Ok(Execution {
        jobs,
        results,
        thread,
    })
}

/// Runs a job's batch and chooses the token of every decode row.
fn execute(backend: &mut dyn ComputeBackend, sampler: &mut Sampler, job: &mut Job) {
    job.error = None;
    if let Err(e) = backend.execute_batch_into(&job.batch, &mut job.result) {
        job.error = Some(e);
        return;
    }
    // The backend chose the token of highest logit for every decode row. Rows that asked for
    // sampling are chosen again from their logits.
    for (i, how) in job.sampling.iter().enumerate() {
        if how.temperature <= 0.0 {
            continue;
        }
        let chosen = job
            .result
            .sampled_tokens
            .get_mut(i)
            .and_then(|(row, token)| Some((backend.logits(*row as usize)?, token)));
        match chosen {
            Some((logits, token)) => *token = sampler.sample(logits, *how),
            None => {
                job.error = Some(EngineError::Backend {
                    backend: backend.name(),
                    reason: format!("no logits for decode row {i} of the batch"),
                });
                return;
            }
        }
    }
}

struct Control<T: Tier0Store> {
    scheduler: Scheduler<T>,
    incoming: Receiver<GenerationRequest>,
    shared: Arc<Shared>,
    exec: Execution,
    /// The job, when it is not with the execution thread.
    home: Option<Job>,
    execute_us: u64,
}

impl<T: Tier0Store> Control<T> {
    fn run(mut self) -> ShutdownReport {
        let fault = self.serve().err().map(|e| {
            tracing::error!("the engine stops: {e}");
            e.to_string()
        });
        self.stop(fault)
    }

    /// The loop. Returns when asked to stop, or with the error that stops the engine.
    fn serve(&mut self) -> Result<()> {
        loop {
            self.take_requests();
            if let Some(job) = self.exec.results.pop() {
                self.execute_us += job.result.telemetry_us;
                let applied = self.scheduler.complete(&job);
                self.home = Some(job);
                applied?;
                self.publish();
            }
            if self.shared.stop.load(Ordering::Acquire) {
                return Ok(());
            }
            let Some(job) = self.home.as_mut() else {
                // A batch is being computed.
                self.scheduler.poll();
                if self.exec.thread.is_finished() {
                    return Err(engine_error("the execution thread ended during a batch"));
                }
                thread::park_timeout(self.nap(WATCHDOG));
                continue;
            };
            if self.scheduler.build(job)? {
                let job = self.home.take().expect("the job is at home");
                if self.exec.jobs.push(job).is_err() {
                    return Err(engine_error("the execution thread is gone"));
                }
                self.exec.thread.thread().unpark();
            } else {
                // Nothing to compute: wait for a request, or for the disk.
                self.publish();
                if self.scheduler.io_pending() {
                    thread::park_timeout(IO_NAP);
                } else {
                    thread::park();
                }
            }
        }
    }

    fn nap(&self, longest: Duration) -> Duration {
        if self.scheduler.io_pending() {
            IO_NAP
        } else {
            longest
        }
    }

    fn take_requests(&mut self) {
        while self.scheduler.has_room() {
            match self.incoming.try_recv() {
                Ok(request) => {
                    // The handle checked the request; if the scheduler still refuses it, its
                    // stream ends without a final event, which its reader can see.
                    if let Err(e) = self.scheduler.submit(request) {
                        tracing::warn!("a request was refused by the scheduler: {e}");
                    }
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
    }

    fn snapshot(&self) -> EngineMetrics {
        EngineMetrics {
            scheduler: self.scheduler.stats(),
            kv: self.scheduler.cache().stats(),
            usage: self.scheduler.cache().usage(),
            live: self.scheduler.live() as u32,
            queued: self.scheduler.queued() as u32,
            execute_us: self.execute_us,
        }
    }

    fn publish(&self) {
        let snapshot = self.snapshot();
        *self
            .shared
            .metrics
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = snapshot;
    }

    fn stop(mut self, fault: Option<String>) -> ShutdownReport {
        self.shared.alive.store(false, Ordering::Release);
        // The backend must be idle before any sequence is released: wait for the batch in
        // flight. Its result is not applied.
        while self.home.is_none() {
            match self.exec.results.pop() {
                Some(job) => self.home = Some(job),
                None if self.exec.thread.is_finished() => break,
                None => thread::park_timeout(Duration::from_millis(1)),
            }
        }
        self.scheduler.shutdown();
        while let Ok(request) = self.incoming.try_recv() {
            request.fail(Failure::Shutdown);
        }
        let metrics = self.snapshot();

        let Control {
            scheduler,
            shared,
            exec,
            ..
        } = self;
        let Execution {
            jobs,
            results,
            thread,
        } = exec;
        drop(jobs);
        thread.thread().unpark();
        let backend = thread.join().ok();
        drop(results);

        let mut cache = scheduler.into_cache();
        let io_error = cache.wait_io().err().map(|e| e.to_string());
        cache.clear_cached();
        let leak = cache.audit_empty().err();
        let metrics = EngineMetrics {
            kv: cache.stats(),
            usage: cache.usage(),
            ..metrics
        };
        // The cache's tier 0 is the backend's pool: the cache goes first.
        drop(cache);
        let execution_thread_joined = backend.is_some();
        drop(backend);
        *shared
            .metrics
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = metrics;
        ShutdownReport {
            metrics,
            fault,
            leak,
            io_error,
            execution_thread_joined,
        }
    }
}
