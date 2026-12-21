//! The CPU backend's threads.
//!
//! A [`Workers`] of `n` threads is the calling thread and `n - 1` threads started when the
//! backend is built. [`Workers::run`] hands out the parts `0..parts` of one piece of work, each
//! to exactly one thread, and returns when all of them are done. Starting a piece of work and
//! taking a part are atomic operations on memory that exists since start-up: nothing is
//! allocated and no lock is taken, so `run` may be used in the decode loop (invariant 1).
//!
//! Which thread computes which part is not determined, so a part must compute the same
//! whatever thread runs it and must share nothing it writes with another part. The backend
//! keeps to that by making a part a set of outputs (rows of a matrix product, one head of one
//! token) each computed by the same code in the same order as on one thread: the results are
//! the same bits for every number of threads.
//!
//! An idle thread first looks for new work for [`SPIN`], because the next piece of work of a
//! batch follows within microseconds, and then parks until it is woken. While it looks it
//! gives its processor to any thread that is ready to run (`yield_now`), which is what keeps
//! a waiting thread of this backend from holding up the engine's other threads.

use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

use engine_core::{EngineError, Result};

/// The most threads a [`Workers`] may have: far more than any machine's processors, and few
/// enough that a mistyped number is refused before thousands of threads are started.
pub const MAX_THREADS: usize = 1024;

/// How long an idle thread looks for new work before it parks.
const SPIN: Duration = Duration::from_micros(200);

/// What the threads are working on: `work(thread, part)` for every part below `parts`.
#[derive(Clone, Copy)]
struct Job {
    work: *const (dyn Fn(usize, usize) + Sync),
    parts: usize,
}

struct Shared {
    /// Counts the pieces of work handed out. A thread that sees a new value has work.
    epoch: AtomicUsize,
    /// Written by `run` while no thread works (see `idle`), read by a thread after it has seen
    /// the epoch that announced it.
    job: UnsafeCell<Option<Job>>,
    /// Who waits for the threads to finish; written like `job`.
    caller: UnsafeCell<Option<Thread>>,
    /// The next part nobody has taken yet.
    next: AtomicUsize,
    /// Started threads that have not finished the current piece of work.
    busy: AtomicUsize,
    /// A part panicked on a started thread.
    panicked: AtomicBool,
    stop: AtomicBool,
}

// SAFETY: `job` and `caller` are the only fields that are not atomics. They are written only by
// `Workers::run` and `Workers::drop`, which take `&mut Workers`, at a time when `busy` is 0,
// which is when no started thread reads them: a thread reads them only between seeing a new
// `epoch` (stored after the write, with `SeqCst`) and decrementing `busy`.
unsafe impl Sync for Shared {}
// SAFETY: the raw pointer in `job` is only dereferenced while `run` keeps its target alive.
unsafe impl Send for Shared {}

impl Shared {
    /// Takes parts until none is left.
    ///
    /// # Safety
    /// `job.work` must be live: this is called only inside the `run` that stored it.
    unsafe fn take_parts(&self, thread: usize, job: Job) {
        // SAFETY: per the contract.
        let work = unsafe { &*job.work };
        loop {
            let part = self.next.fetch_add(1, Ordering::Relaxed);
            if part >= job.parts {
                break;
            }
            work(thread, part);
        }
    }

    fn started_thread(&self, index: usize) {
        let mut seen = 0;
        loop {
            let mut spin_until = Instant::now() + SPIN;
            let epoch = loop {
                let now = self.epoch.load(Ordering::SeqCst);
                if now != seen {
                    break now;
                }
                if Instant::now() < spin_until {
                    thread::yield_now();
                } else {
                    thread::park();
                    // Woken for work, or spuriously: look again, and briefly.
                    spin_until = Instant::now();
                }
            };
            seen = epoch;
            if self.stop.load(Ordering::SeqCst) {
                return;
            }
            // SAFETY: a new epoch was stored after `job` and `caller` were written, and `run`
            // does not write them again before this thread has decremented `busy`.
            let (job, caller) = unsafe { ((*self.job.get()), (*self.caller.get()).clone()) };
            if let Some(job) = job {
                // SAFETY: `run` waits for `busy` to reach 0 before it returns or unwinds, so
                // the closure is alive.
                let done = catch_unwind(AssertUnwindSafe(|| unsafe {
                    self.take_parts(index, job);
                }));
                if done.is_err() {
                    self.panicked.store(true, Ordering::SeqCst);
                }
            }
            if self.busy.fetch_sub(1, Ordering::SeqCst) == 1 {
                if let Some(caller) = caller {
                    caller.unpark();
                }
            }
        }
    }

    /// Waits until every started thread has finished the current piece of work.
    fn idle(&self) {
        let spin_until = Instant::now() + SPIN;
        while self.busy.load(Ordering::SeqCst) != 0 {
            if Instant::now() < spin_until {
                thread::yield_now();
            } else {
                // The thread that brings `busy` to 0 unparks this one; a wake-up that came
                // before the park makes the park return at once.
                thread::park();
            }
        }
    }
}

/// Waits for the started threads even if the calling thread's own part panics: they hold a
/// pointer to a closure on its stack.
struct WaitForThreads<'a>(&'a Shared);

impl Drop for WaitForThreads<'_> {
    fn drop(&mut self) {
        self.0.idle();
    }
}

pub(crate) struct Workers {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub(super) packed: Vec<super::kimi_dot::Block>,
    shared: Arc<Shared>,
    started: Vec<JoinHandle<()>>,
}

impl Workers {
    /// `threads` threads, the caller's included. One thread starts none.
    pub fn new(threads: usize) -> Result<Workers> {
        if threads == 0 {
            return Err(EngineError::Config(
                "the CPU backend needs at least one thread".to_owned(),
            ));
        }
        if threads > MAX_THREADS {
            return Err(EngineError::Config(format!(
                "{threads} threads for the CPU backend: at most {MAX_THREADS}"
            )));
        }
        let shared = Arc::new(Shared {
            epoch: AtomicUsize::new(0),
            job: UnsafeCell::new(None),
            caller: UnsafeCell::new(None),
            next: AtomicUsize::new(0),
            busy: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        });
        let mut workers = Workers {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            packed: Vec::new(),
            shared,
            started: Vec::with_capacity(threads - 1),
        };
        for index in 1..threads {
            let shared = workers.shared.clone();
            let handle = thread::Builder::new()
                .name(format!("vortex-cpu-{index}"))
                .spawn(move || shared.started_thread(index))
                .map_err(|e| EngineError::Backend {
                    backend: super::NAME,
                    reason: format!("thread {index} of {threads} could not be started: {e}"),
                })?;
            // On an error above, dropping `workers` stops the threads started so far.
            workers.started.push(handle);
        }
        Ok(workers)
    }

    /// The number of threads, the caller's included: the bound of `work`'s first argument.
    pub fn threads(&self) -> usize {
        self.started.len() + 1
    }

    /// Calls `work(thread, part)` once for every `part` below `parts`, on this thread
    /// (`thread` 0) and the started ones (`thread` 1 and up), and returns when all calls have
    /// returned. No two calls running at once have the same `thread`.
    ///
    /// It also waits for every started thread to have looked at this piece of work, even
    /// one that found no part left: that is what lets the threads use `work`, which lives on
    /// the caller's stack. A thread that had parked costs its wake-up here.
    ///
    /// # Panics
    /// If a call panics, once all threads have finished.
    pub fn run(&mut self, parts: usize, work: &(dyn Fn(usize, usize) + Sync)) {
        if self.started.is_empty() || parts < 2 {
            for part in 0..parts {
                work(0, part);
            }
            return;
        }
        let shared = &*self.shared;
        // SAFETY: only the lifetime changes. The pointer is used by the started threads until
        // `busy` is 0, and `WaitForThreads` keeps this call from ending before that.
        let work: &'static (dyn Fn(usize, usize) + Sync) = unsafe { std::mem::transmute(work) };
        let job = Job { work, parts };
        // SAFETY: `&mut self` excludes another `run`, and `busy` is 0 (every `run` ends with
        // `idle`), so no started thread is reading the cells.
        unsafe {
            *shared.job.get() = Some(job);
            let caller = &mut *shared.caller.get();
            // A clone is a reference count, not an allocation; it is taken only when the
            // backend has moved to another thread since the last piece of work.
            if caller.as_ref().map(Thread::id) != Some(thread::current().id()) {
                *caller = Some(thread::current());
            }
        }
        // A piece of work whose parts panicked on this thread and on another left it set.
        shared.panicked.store(false, Ordering::SeqCst);
        shared.next.store(0, Ordering::SeqCst);
        shared.busy.store(self.started.len(), Ordering::SeqCst);
        shared.epoch.fetch_add(1, Ordering::SeqCst);
        for handle in &self.started {
            handle.thread().unpark();
        }
        {
            let _wait = WaitForThreads(shared);
            // SAFETY: `work` is this call's argument.
            unsafe { shared.take_parts(0, job) };
        }
        if shared.panicked.swap(false, Ordering::SeqCst) {
            panic!("a part of the CPU backend's work panicked on another thread");
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        // SAFETY: `&mut self`, and `busy` is 0 as in `run`.
        unsafe { *self.shared.job.get() = None };
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        for handle in &self.started {
            handle.thread().unpark();
        }
        // All of them are joined before a panic of one is passed on.
        let mut first_panic = None;
        for handle in self.started.drain(..) {
            if let Err(panic) = handle.join() {
                first_panic.get_or_insert(panic);
            }
        }
        if let Some(panic) = first_panic {
            if !thread::panicking() {
                resume_unwind(panic);
            }
        }
    }
}

/// The number of threads the CPU backend uses when none is asked for: the performance cores
/// on Apple Silicon (the efficiency cores are several times slower, and a part given to one
/// holds up the rest), and elsewhere one fewer than the processors the operating system lets
/// this process use, and at least one. The one left is for the rest of the engine: the
/// control thread, the cache's I/O and the server's threads have to run while a batch is
/// computed, and with a thread of this backend on every processor they wait for one (seen on
/// Linux: a request's cancellation arrived after the engine had computed all its tokens).
pub fn default_threads() -> usize {
    #[cfg(target_os = "macos")]
    {
        let mut cores: i32 = 0;
        let mut size = std::mem::size_of::<i32>();
        // SAFETY: the name is a NUL-terminated string, and `cores` and `size` describe four
        // writable bytes.
        let status = unsafe {
            libc::sysctlbyname(
                c"hw.perflevel0.physicalcpu".as_ptr(),
                (&raw mut cores).cast(),
                &raw mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if status == 0 && cores > 0 {
            return cores as usize;
        }
    }
    thread::available_parallelism()
        .map_or(1, usize::from)
        .saturating_sub(1)
        .max(1)
}

/// A slice that the parts of one piece of work write disjoint places of.
pub(crate) struct Parted<'a, T> {
    base: *mut T,
    len: usize,
    _slice: std::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: it is a `&mut [T]` whose users promise (on every method) not to touch the same
// element from two threads.
unsafe impl<T: Send> Sync for Parted<'_, T> {}

impl<'a, T> Parted<'a, T> {
    pub fn new(slice: &'a mut [T]) -> Parted<'a, T> {
        Parted {
            base: slice.as_mut_ptr(),
            len: slice.len(),
            _slice: std::marker::PhantomData,
        }
    }

    /// # Safety
    /// No other part may read or write element `index` during this piece of work.
    ///
    /// # Panics
    /// If `index` is outside the slice.
    #[inline]
    pub unsafe fn set(&self, index: usize, value: T) {
        assert!(index < self.len);
        // SAFETY: in bounds (checked), and exclusive per the contract.
        unsafe { self.base.add(index).write(value) };
    }

    /// # Safety
    /// No other part may read or write `start..start + len` while the returned slice is used.
    ///
    /// # Panics
    /// If the range is outside the slice.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        assert!(start <= self.len && len <= self.len - start);
        // SAFETY: in bounds (checked), and exclusive per the contract.
        unsafe { std::slice::from_raw_parts_mut(self.base.add(start), len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn every_part_runs_once_whatever_the_number_of_threads() {
        for threads in [1, 2, 3, 8] {
            let mut workers = Workers::new(threads).unwrap();
            assert_eq!(workers.threads(), threads);
            for parts in [0, 1, 2, 7, 64, 1000] {
                let mut seen = vec![0u32; parts];
                let out = Parted::new(&mut seen);
                let calls = AtomicUsize::new(0);
                workers.run(parts, &|thread, part| {
                    assert!(thread < threads);
                    calls.fetch_add(1, Ordering::Relaxed);
                    // SAFETY: each part has its own element.
                    let slot = unsafe { out.slice(part, 1) };
                    slot[0] += 1 + part as u32;
                });
                assert_eq!(calls.load(Ordering::Relaxed), parts);
                let expect: Vec<u32> = (0..parts as u32).map(|p| p + 1).collect();
                assert_eq!(seen, expect, "{threads} threads, {parts} parts");
            }
        }
    }

    #[test]
    fn the_started_threads_do_part_of_the_work() {
        let mut workers = Workers::new(4).unwrap();
        let by_thread: Vec<AtomicU64> = (0..4).map(|_| AtomicU64::new(0)).collect();
        // Parts long enough that the caller cannot take them all before the others wake.
        for _ in 0..20 {
            workers.run(64, &|thread, _| {
                by_thread[thread].fetch_add(1, Ordering::Relaxed);
                thread::sleep(Duration::from_micros(200));
            });
        }
        let counts: Vec<u64> = by_thread
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect();
        assert_eq!(counts.iter().sum::<u64>(), 20 * 64);
        assert!(counts.iter().all(|&c| c > 0), "{counts:?}");
    }

    #[test]
    fn no_two_parts_run_at_once_with_the_same_thread_number() {
        let mut workers = Workers::new(6).unwrap();
        let inside: Vec<AtomicBool> = (0..6).map(|_| AtomicBool::new(false)).collect();
        for _ in 0..20 {
            workers.run(48, &|thread, _| {
                assert!(!inside[thread].swap(true, Ordering::SeqCst));
                thread::sleep(Duration::from_micros(50));
                assert!(inside[thread].swap(false, Ordering::SeqCst));
            });
        }
    }

    #[test]
    fn work_after_the_threads_have_parked_is_done() {
        let mut workers = Workers::new(3).unwrap();
        for round in 0..3 {
            thread::sleep(SPIN * 20);
            let sum = AtomicUsize::new(0);
            workers.run(100, &|_, part| {
                sum.fetch_add(part, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 4950, "round {round}");
        }
    }

    #[test]
    fn a_panic_in_a_part_reaches_the_caller_and_the_threads_go_on() {
        let mut workers = Workers::new(4).unwrap();
        for bad in [0usize, 63] {
            let result = catch_unwind(AssertUnwindSafe(|| {
                workers.run(64, &|_, part| {
                    thread::sleep(Duration::from_micros(100));
                    assert!(part != bad, "part {bad} fails");
                });
            }));
            assert!(result.is_err());
            let sum = AtomicUsize::new(0);
            workers.run(10, &|_, part| {
                sum.fetch_add(part, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 45);
        }
        // A panic on a started thread only: the caller's own parts all succeed.
        let on_started = AtomicUsize::new(0);
        let result = catch_unwind(AssertUnwindSafe(|| {
            workers.run(64, &|thread, _| {
                thread::sleep(Duration::from_micros(100));
                if thread != 0 {
                    on_started.fetch_add(1, Ordering::Relaxed);
                    panic!("a started thread fails");
                }
            });
        }));
        assert!(on_started.load(Ordering::Relaxed) > 0);
        assert!(result.is_err());
        let sum = AtomicUsize::new(0);
        workers.run(10, &|_, part| {
            sum.fetch_add(part, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 45);
    }

    #[test]
    fn work_whose_every_part_panics_leaves_nothing_behind() {
        let mut workers = Workers::new(4).unwrap();
        for _ in 0..3 {
            let result = catch_unwind(AssertUnwindSafe(|| {
                workers.run(64, &|_, _| {
                    thread::sleep(Duration::from_micros(100));
                    panic!("every part fails");
                });
            }));
            assert!(result.is_err());
            // The caller's own panic ended the call; the next piece of work is sound.
            let sum = AtomicUsize::new(0);
            workers.run(10, &|_, part| {
                sum.fetch_add(part, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 45);
        }
    }

    #[test]
    fn a_place_outside_the_slice_is_refused() {
        let mut data = vec![0u8; 8];
        let parted = Parted::new(&mut data);
        // SAFETY: one thread, and each call is in bounds or refused before it writes.
        unsafe {
            parted.set(7, 1);
            assert_eq!(parted.slice(6, 2), &[0, 1]);
            assert!(parted.slice(8, 0).is_empty());
        }
        let refused = |attempt: &dyn Fn()| catch_unwind(AssertUnwindSafe(attempt)).is_err();
        let attempts: [&dyn Fn(); 4] = [
            // SAFETY: out of bounds, so refused before anything is touched.
            &|| unsafe { parted.set(8, 1) },
            // SAFETY: as above.
            &|| unsafe { parted.slice(7, 2).fill(1) },
            // SAFETY: as above.
            &|| unsafe { parted.slice(9, 0).fill(1) },
            // SAFETY: as above.
            &|| unsafe { parted.slice(1, usize::MAX).fill(1) },
        ];
        for attempt in attempts {
            assert!(refused(attempt));
        }
    }

    #[test]
    fn work_may_come_from_another_thread_than_the_one_that_built_them() {
        let mut workers = Workers::new(3).unwrap();
        let sum = AtomicUsize::new(0);
        workers.run(10, &|_, part| {
            sum.fetch_add(part, Ordering::Relaxed);
        });
        let (mut workers, sum) = thread::spawn(move || {
            for _ in 0..50 {
                workers.run(10, &|_, part| {
                    sum.fetch_add(part, Ordering::Relaxed);
                    thread::sleep(Duration::from_micros(50));
                });
            }
            (workers, sum)
        })
        .join()
        .unwrap();
        workers.run(10, &|_, part| {
            sum.fetch_add(part, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 52 * 45);
    }

    #[test]
    fn no_threads_is_refused_and_dropping_stops_them() {
        assert!(matches!(Workers::new(0), Err(EngineError::Config(_))));
        assert!(matches!(
            Workers::new(MAX_THREADS + 1),
            Err(EngineError::Config(_))
        ));
        assert!(matches!(
            Workers::new(usize::MAX),
            Err(EngineError::Config(_))
        ));
        let workers = Workers::new(5).unwrap();
        let shared = workers.shared.clone();
        drop(workers);
        // Every started thread held a reference; all have ended.
        assert_eq!(Arc::strong_count(&shared), 1);
        assert!(default_threads() >= 1);
        // Off Apple Silicon one processor is left for the engine's other threads.
        #[cfg(not(target_os = "macos"))]
        assert_eq!(
            default_threads(),
            thread::available_parallelism()
                .map_or(1, usize::from)
                .max(2)
                - 1
        );
    }
}
