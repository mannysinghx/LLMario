//! The thread-pool engine: worker threads calling `pread` and `pwrite`.
//!
//! Requests travel to the workers through a bounded channel; completions come back through a
//! queue of fixed capacity behind a mutex and a condition variable. Both are created, and the
//! lock and condition variable used once, when the engine is built, so submitting, reaping and
//! waiting never allocate, whichever thread does them. (A channel was not used for completions
//! because its blocking receive allocates a per-thread context the first time a thread waits.)
//! With the file opened for Direct I/O (`O_DIRECT`, or `F_NOCACHE` on macOS) each call goes to
//! the device without passing through the page cache.

use super::{IoCompletion, IoEngine, IoRequest};
use crossbeam_channel::{Sender, bounded};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

/// How long a blocking reap sleeps before checking that the workers are still alive.
const LIVENESS_CHECK: Duration = Duration::from_millis(250);

/// Finished requests, waiting to be reaped.
struct Done {
    /// Never holds more than the engine's capacity, which it is created with.
    queue: Mutex<Vec<IoCompletion>>,
    ready: Condvar,
}

impl Done {
    /// A worker never panics while holding the lock, and the queue is valid at every point, so
    /// a poisoned lock is still usable.
    fn lock(&self) -> MutexGuard<'_, Vec<IoCompletion>> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub struct ThreadPoolEngine {
    /// `None` once the engine is shutting down; dropping the sender stops the workers.
    jobs: Option<Sender<IoRequest>>,
    done: Arc<Done>,
    workers: Vec<JoinHandle<()>>,
    capacity: usize,
    in_flight: usize,
}

impl ThreadPoolEngine {
    pub fn new(file: Arc<File>, threads: u32, depth: u32) -> std::io::Result<Self> {
        let capacity = depth as usize;
        let (jobs, jobs_rx) = bounded::<IoRequest>(capacity);
        let done = Arc::new(Done {
            queue: Mutex::new(Vec::with_capacity(capacity)),
            ready: Condvar::new(),
        });
        // Some platforms set a lock or a condition variable up on first use. Use both now, so
        // that no later call is the first.
        drop(
            done.ready
                .wait_timeout(done.lock(), Duration::ZERO)
                .unwrap_or_else(PoisonError::into_inner),
        );
        let mut workers = Vec::with_capacity(threads as usize);
        for n in 0..threads {
            let (file, jobs_rx, done) = (Arc::clone(&file), jobs_rx.clone(), Arc::clone(&done));
            let worker = std::thread::Builder::new()
                .name(format!("vortex-kv-io-{n}"))
                .spawn(move || {
                    for req in jobs_rx {
                        let result = transfer(&file, &req);
                        done.lock().push(IoCompletion { id: req.id, result });
                        done.ready.notify_one();
                    }
                })?;
            workers.push(worker);
        }
        Ok(ThreadPoolEngine {
            jobs: Some(jobs),
            done,
            workers,
            capacity,
            in_flight: 0,
        })
    }
}

fn transfer(file: &File, req: &IoRequest) -> std::io::Result<()> {
    if req.write {
        // SAFETY: by the contract of `IoEngine::submit` the buffer is valid for `len` bytes and
        // not modified until this request completes.
        let buf = unsafe { std::slice::from_raw_parts(req.buf.cast_const(), req.len) };
        file.write_all_at(buf, req.offset)
    } else {
        // SAFETY: by the contract of `IoEngine::submit` the buffer is valid for `len` bytes and
        // nothing else accesses it until this request completes.
        let buf = unsafe { std::slice::from_raw_parts_mut(req.buf, req.len) };
        file.read_exact_at(buf, req.offset)
    }
}

impl IoEngine for ThreadPoolEngine {
    fn name(&self) -> &'static str {
        "thread pool (pread/pwrite)"
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn in_flight(&self) -> usize {
        self.in_flight
    }

    unsafe fn submit(&mut self, req: IoRequest) -> std::io::Result<()> {
        if self.in_flight == self.capacity {
            return Err(std::io::ErrorKind::WouldBlock.into());
        }
        let jobs = self.jobs.as_ref().expect("jobs is only taken in drop");
        // The channel holds `capacity` requests and fewer than that are in flight, so this
        // cannot block. It fails only if every worker has died.
        jobs.try_send(req)
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::BrokenPipe))?;
        self.in_flight += 1;
        Ok(())
    }

    fn reap(&mut self, wait: bool, out: &mut Vec<IoCompletion>) -> std::io::Result<()> {
        let mut queue = self.done.lock();
        if wait && self.in_flight > 0 {
            while queue.is_empty() {
                let (guard, timeout) = self
                    .done
                    .ready
                    .wait_timeout(queue, LIVENESS_CHECK)
                    .unwrap_or_else(PoisonError::into_inner);
                queue = guard;
                // A worker only exits early by panicking. Then a request may never complete:
                // report that instead of waiting for ever.
                if queue.is_empty()
                    && timeout.timed_out()
                    && self.workers.iter().any(JoinHandle::is_finished)
                {
                    return Err(std::io::ErrorKind::BrokenPipe.into());
                }
            }
        }
        self.in_flight -= queue.len();
        out.append(&mut queue);
        Ok(())
    }
}

impl Drop for ThreadPoolEngine {
    fn drop(&mut self) {
        // Closing the job channel lets each worker finish what is queued and exit; joining them
        // guarantees that no transfer touches a caller's buffer after the engine is gone.
        self.jobs = None;
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}
