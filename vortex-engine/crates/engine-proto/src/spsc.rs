//! A bounded, lock-free, single-producer single-consumer ring buffer.
//!
//! [`channel`] returns the two halves. [`Producer::push`] and [`Consumer::pop`] never block,
//! never allocate and never spin: each is a few loads and one store. A full ring hands the value
//! back to the producer; an empty ring returns `None`.
//!
//! How it works: `head` (next slot to read) and `tail` (next slot to write) are free-running
//! counters; a slot's index is the counter masked by the capacity, which is a power of two.
//! Only the consumer stores `head` and only the producer stores `tail`, so each side needs one
//! `Release` store to publish and one `Acquire` load to observe. Each side also keeps a private
//! copy of the other side's counter and refreshes it only when the ring looks full (or empty),
//! which keeps the two counters' cache lines from bouncing between cores on every call.

use crossbeam_utils::CachePadded;
use engine_core::{EngineError, Result};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Largest capacity [`channel`] accepts.
pub const MAX_CAPACITY: usize = 1 << 30;

struct Ring<T> {
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
    mask: usize,
    /// Next position to read. Stored by the consumer only.
    head: CachePadded<AtomicUsize>,
    /// Next position to write. Stored by the producer only.
    tail: CachePadded<AtomicUsize>,
}

// SAFETY: a slot is touched by exactly one side at a time. The producer writes slot `tail` and
// only then publishes `tail + 1`; the consumer reads a slot only once it has observed a `tail`
// beyond it, and publishes `head + 1` only after it has moved the value out. So the two threads
// never access the same slot concurrently, and sending values of `T` between them needs only
// `T: Send`.
unsafe impl<T: Send> Send for Ring<T> {}
// SAFETY: as above; `Sync` is needed because both halves hold an `Arc` of the ring.
unsafe impl<T: Send> Sync for Ring<T> {}

impl<T> Drop for Ring<T> {
    fn drop(&mut self) {
        let tail = *self.tail.get_mut();
        let mut pos = *self.head.get_mut();
        while pos != tail {
            // SAFETY: positions in `head..tail` were written by `push` and not yet moved out by
            // `pop`, and `&mut self` means neither half exists any more.
            unsafe { self.slots[pos & self.mask].get_mut().assume_init_drop() };
            pos = pos.wrapping_add(1);
        }
    }
}

/// Creates a ring that holds at least `capacity` values (rounded up to a power of two).
pub fn channel<T>(capacity: usize) -> Result<(Producer<T>, Consumer<T>)> {
    if capacity == 0 || capacity > MAX_CAPACITY {
        return Err(EngineError::Config(format!(
            "SPSC ring capacity must be between 1 and {MAX_CAPACITY}, got {capacity}"
        )));
    }
    let capacity = capacity.next_power_of_two();
    let slots: Box<[UnsafeCell<MaybeUninit<T>>]> = (0..capacity)
        .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
        .collect();
    let ring = Arc::new(Ring {
        slots,
        mask: capacity - 1,
        head: CachePadded::new(AtomicUsize::new(0)),
        tail: CachePadded::new(AtomicUsize::new(0)),
    });
    Ok((
        Producer {
            ring: Arc::clone(&ring),
            tail: 0,
            head_seen: 0,
        },
        Consumer {
            ring,
            head: 0,
            tail_seen: 0,
        },
    ))
}

/// The writing half. Not `Clone`, and its methods take `&mut self`: one producer only.
pub struct Producer<T> {
    ring: Arc<Ring<T>>,
    tail: usize,
    /// The consumer's `head` as of the last time the ring looked full.
    head_seen: usize,
}

impl<T> Producer<T> {
    /// Appends a value. A full ring returns it in `Err`.
    pub fn push(&mut self, value: T) -> std::result::Result<(), T> {
        let capacity = self.ring.slots.len();
        if self.tail.wrapping_sub(self.head_seen) == capacity {
            self.head_seen = self.ring.head.load(Ordering::Acquire);
            if self.tail.wrapping_sub(self.head_seen) == capacity {
                return Err(value);
            }
        }
        let slot = &self.ring.slots[self.tail & self.ring.mask];
        // SAFETY: `tail - head < capacity`, so the consumer has already moved out whatever this
        // slot held and will not look at it again until `tail` is published below. This is the
        // only producer, so nothing else writes the slot.
        unsafe { (*slot.get()).write(value) };
        self.tail = self.tail.wrapping_add(1);
        self.ring.tail.store(self.tail, Ordering::Release);
        Ok(())
    }

    pub fn capacity(&self) -> usize {
        self.ring.slots.len()
    }

    /// Values in the ring right now. The consumer may be removing some, so this is an upper
    /// bound.
    pub fn len(&self) -> usize {
        self.tail
            .wrapping_sub(self.ring.head.load(Ordering::Acquire))
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the consumer has been dropped (nothing pushed from now on will be read).
    pub fn is_closed(&self) -> bool {
        Arc::strong_count(&self.ring) == 1
    }
}

/// The reading half. Not `Clone`, and its methods take `&mut self`: one consumer only.
pub struct Consumer<T> {
    ring: Arc<Ring<T>>,
    head: usize,
    /// The producer's `tail` as of the last time the ring looked empty.
    tail_seen: usize,
}

impl<T> Consumer<T> {
    /// Removes the oldest value, or returns `None` if the ring is empty.
    pub fn pop(&mut self) -> Option<T> {
        if self.head == self.tail_seen {
            self.tail_seen = self.ring.tail.load(Ordering::Acquire);
            if self.head == self.tail_seen {
                return None;
            }
        }
        let slot = &self.ring.slots[self.head & self.ring.mask];
        // SAFETY: `head < tail`, so the producer wrote this slot before the `Release` store that
        // published `tail`, and the `Acquire` load above makes that write visible. This is the
        // only consumer, and `head` advances below, so the value is moved out exactly once.
        let value = unsafe { (*slot.get()).assume_init_read() };
        self.head = self.head.wrapping_add(1);
        self.ring.head.store(self.head, Ordering::Release);
        Some(value)
    }

    pub fn capacity(&self) -> usize {
        self.ring.slots.len()
    }

    /// Values waiting right now. The producer may be adding more, so this is a lower bound.
    pub fn len(&self) -> usize {
        self.ring
            .tail
            .load(Ordering::Acquire)
            .wrapping_sub(self.head)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the producer has been dropped. Values already in the ring can still be popped.
    pub fn is_closed(&self) -> bool {
        Arc::strong_count(&self.ring) == 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn capacity_is_validated_and_rounded_up() {
        assert!(channel::<u8>(0).is_err());
        assert!(channel::<u8>(MAX_CAPACITY + 1).is_err());
        for (asked, got) in [(1, 1), (2, 2), (3, 4), (5, 8), (1000, 1024)] {
            let (tx, rx) = channel::<u8>(asked).unwrap();
            assert_eq!(tx.capacity(), got);
            assert_eq!(rx.capacity(), got);
        }
    }

    #[test]
    fn fifo_order_full_and_empty() {
        let (mut tx, mut rx) = channel::<u32>(4).unwrap();
        assert_eq!(rx.pop(), None);
        assert!(tx.is_empty() && rx.is_empty());
        for v in 0..4 {
            tx.push(v).unwrap();
        }
        assert_eq!(tx.len(), 4);
        assert_eq!(tx.push(99), Err(99), "a full ring hands the value back");
        assert_eq!(rx.pop(), Some(0));
        tx.push(4).unwrap();
        assert_eq!(tx.push(100), Err(100));
        for v in 1..=4 {
            assert_eq!(rx.pop(), Some(v));
        }
        assert_eq!(rx.pop(), None);
    }

    #[test]
    fn positions_wrap_around_many_times() {
        let (mut tx, mut rx) = channel::<u64>(2).unwrap();
        for v in 0..10_001u64 {
            tx.push(v).unwrap();
            if v % 2 == 1 {
                assert_eq!(rx.pop(), Some(v - 1));
                assert_eq!(rx.pop(), Some(v));
            }
        }
        assert_eq!(rx.pop(), Some(10_000));
        assert_eq!(rx.pop(), None);
    }

    #[test]
    fn the_counters_may_overflow() {
        // Start both counters three steps before `usize::MAX` so that they wrap.
        let (mut tx, mut rx) = channel::<u32>(4).unwrap();
        let start = usize::MAX - 2;
        tx.ring.head.store(start, Ordering::Relaxed);
        tx.ring.tail.store(start, Ordering::Relaxed);
        (tx.tail, tx.head_seen, rx.head, rx.tail_seen) = (start, start, start, start);
        for round in 0..5u32 {
            for v in 0..4 {
                tx.push(round * 10 + v).unwrap();
            }
            assert!(tx.push(0).is_err());
            for v in 0..4 {
                assert_eq!(rx.pop(), Some(round * 10 + v));
            }
            assert_eq!(rx.pop(), None);
        }
    }

    struct CountsDrops<'a>(&'a AtomicUsize);
    impl Drop for CountsDrops<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn values_left_in_the_ring_are_dropped_once() {
        let drops = AtomicUsize::new(0);
        {
            let (mut tx, mut rx) = channel(8).unwrap();
            for _ in 0..6 {
                assert!(tx.push(CountsDrops(&drops)).is_ok());
            }
            drop(rx.pop());
            drop(rx.pop());
            assert_eq!(drops.load(Ordering::Relaxed), 2);
            // A rejected push must not drop or duplicate the value.
            for _ in 0..4 {
                assert!(tx.push(CountsDrops(&drops)).is_ok());
            }
            let rejected = tx.push(CountsDrops(&drops));
            assert!(rejected.is_err());
            assert_eq!(drops.load(Ordering::Relaxed), 2);
            drop(rejected);
            assert_eq!(drops.load(Ordering::Relaxed), 3);
        }
        // 11 values were created: 2 popped, 1 rejected, 8 dropped with the ring.
        assert_eq!(drops.load(Ordering::Relaxed), 11);
    }

    #[test]
    fn each_half_sees_the_other_go_away() {
        let (mut tx, rx) = channel::<u8>(2).unwrap();
        assert!(!tx.is_closed() && !rx.is_closed());
        tx.push(7).unwrap();
        drop(rx);
        assert!(tx.is_closed());

        let (mut tx, mut rx) = channel::<u8>(2).unwrap();
        tx.push(7).unwrap();
        drop(tx);
        assert!(rx.is_closed());
        assert_eq!(
            rx.pop(),
            Some(7),
            "values already queued survive the producer"
        );
        assert_eq!(rx.pop(), None);
    }
}
