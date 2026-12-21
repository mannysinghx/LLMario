//! Invariant 1: no allocation in the per-token loop.
//!
//! A counting global allocator is armed on the control thread while it drives the cache through
//! everything the decode loop does: single-token appends and commits, sealing, prefix hits,
//! merging at seal, copy-on-write, forks, releases, eviction, watermark maintenance, and NVMe
//! spills and restores (whose transfers run on other threads; submitting and reaping them is
//! what the control thread does). One allocation anywhere fails the test and names the
//! operation.

use engine_core::{EngineError, Watermarks};
use engine_kv::io::IoEngineKind;
use engine_kv::{HashDomain, HostTier0, KvCache, KvConfig, NvmeConfig, SeqId, SeqStatus};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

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

fn allocations() -> u64 {
    ALLOCATIONS.with(Cell::get)
}

const B: usize = 16;
const OPS: [&str; 10] = [
    "begin_sequence",
    "append",
    "commit",
    "fork",
    "release",
    "maintain",
    "poll_io",
    "wait_io",
    "status",
    "rollback",
];

struct Tally([u64; OPS.len()]);

impl Tally {
    /// Runs `f` and charges its allocations to operation `op`.
    fn charge<R>(&mut self, op: usize, f: impl FnOnce() -> R) -> R {
        let before = allocations();
        let result = f();
        self.0[op] += allocations() - before;
        result
    }
}

fn exhausted<R>(result: &Result<R, EngineError>) -> bool {
    matches!(result, Err(EngineError::KvExhausted { .. }))
}

fn decode_loop(unified: bool) {
    let dir = tempfile::tempdir().unwrap();
    let block_bytes = 6000;
    let tier0 = if unified {
        HostTier0::unified(48, block_bytes)
    } else {
        HostTier0::discrete(48, block_bytes)
    }
    .unwrap();
    let cfg = KvConfig {
        block_tokens: B as u32,
        block_bytes,
        tier1_slots: if unified { 0 } else { 16 },
        pin_tier1: false,
        nvme: Some(NvmeConfig {
            path: dir.path().join("kv_cache.bin"),
            slots: 32,
            direct_io: true,
            engine: IoEngineKind::ThreadPool,
            io_depth: 4,
            io_threads: 2,
        }),
        max_sequences: 5,
        max_blocks_per_seq: 16,
        max_unsealed_tokens: 64,
        watermarks: Watermarks::default(),
    };
    let domain = HashDomain::new(7, 1, 0, HashDomain::SINGLE_USER_SALT);
    let mut cache = KvCache::new(cfg, domain, tier0).unwrap();

    // Everything the loop needs is made before it starts. Prompts 0 and 1 share 4 blocks.
    // Each of the 3 running sequences alternates between two prompts, so a prompt's blocks
    // sit unused for a while, are spilled to NVMe, and are read back when it returns.
    let token = |n: usize| (n as u32).wrapping_mul(2_654_435_761) % 50_000;
    let prompts: Vec<Vec<u32>> = (0..6)
        .map(|p: usize| {
            (0..9 * B + 5)
                .map(|i| {
                    token(if p < 2 && i < 4 * B {
                        i
                    } else {
                        1000 * (p + 1) + i
                    })
                })
                .collect()
        })
        .collect();
    let mut seqs: [Option<SeqId>; 3] = [None; 3];
    let mut generation = [0usize; 3];
    let mut slots = [0u32; 64];
    let mut tally = Tally([0; OPS.len()]);
    let mut steps_with_a_token = 0u32;
    let mut draft = [0u32; 20];
    let mut drafts = 0u32;

    ARMED.with(|armed| armed.set(true));
    for step in 0..30_000usize {
        cache.advance_tick();
        let k = step % 3;
        let p = k + 3 * (generation[k] % 2);
        match seqs[k] {
            None => {
                let begun = tally.charge(0, || cache.begin_sequence(&prompts[p]));
                if exhausted(&begun) {
                    continue;
                }
                let (id, matched) = begun.unwrap();
                if tally.charge(8, || cache.status(id)).unwrap() != SeqStatus::Ready {
                    tally.charge(7, || cache.wait_io()).unwrap();
                    assert_eq!(cache.status(id).unwrap(), SeqStatus::Ready);
                }
                // Chunked prefill of what the cache did not have.
                let mut ok = true;
                for chunk in prompts[p][matched..].chunks(48) {
                    let n = chunk.len();
                    let appended = tally.charge(1, || cache.append(id, chunk, &mut slots[..n]));
                    if exhausted(&appended) {
                        ok = false;
                        break;
                    }
                    appended.unwrap();
                    tally.charge(2, || cache.commit(id, n)).unwrap();
                }
                if ok {
                    seqs[k] = Some(id);
                } else {
                    tally.charge(4, || cache.release(id)).unwrap();
                }
            }
            Some(id) => {
                // One decode step. The token depends on the position only, so that a later
                // generation of this sequence recomputes blocks the cache still has.
                let len = cache.len(id).unwrap() as usize;
                let next = [token(7919 * (p + 1) + len)];
                let appended = tally.charge(1, || cache.append(id, &next, &mut slots[..1]));
                if exhausted(&appended) || len + 1 >= 14 * B {
                    // Preempted, or finished.
                    tally.charge(4, || cache.release(id)).unwrap();
                    seqs[k] = None;
                    generation[k] += 1;
                } else {
                    appended.unwrap();
                    let slot = slots[0];
                    cache.tier0_mut().slot_mut(slot / B as u32)[slot as usize % B] = step as u8;
                    tally.charge(2, || cache.commit(id, 1)).unwrap();
                    steps_with_a_token += 1;
                    // A speculative draft of 20 tokens of which the first 3 are confirmed:
                    // they are the tokens this sequence would have produced anyway.
                    if step % 7 == 3 {
                        for (i, t) in draft.iter_mut().enumerate() {
                            let truth = token(7919 * (p + 1) + len + 1 + i);
                            *t = if i < 3 { truth } else { truth ^ 1 };
                        }
                        let appended =
                            tally.charge(1, || cache.append(id, &draft, &mut slots[..20]));
                        if !exhausted(&appended) {
                            appended.unwrap();
                            tally.charge(2, || cache.commit(id, 3)).unwrap();
                            let dropped = tally.charge(9, || cache.rollback(id)).unwrap();
                            assert_eq!(dropped, 17);
                            drafts += 1;
                        }
                    }
                    // A fork that writes one token of its own (copying the shared tail) and
                    // goes away.
                    if step % 11 == 0 {
                        let forked = tally.charge(3, || cache.fork(id));
                        if !exhausted(&forked) {
                            let fork = forked.unwrap();
                            let other = [token(step)];
                            let appended =
                                tally.charge(1, || cache.append(fork, &other, &mut slots[..1]));
                            if !exhausted(&appended) {
                                appended.unwrap();
                                tally.charge(2, || cache.commit(fork, 1)).unwrap();
                            }
                            tally.charge(4, || cache.release(fork)).unwrap();
                        }
                    }
                }
            }
        }
        tally.charge(5, || cache.maintain()).unwrap();
        tally.charge(6, || cache.poll_io()).unwrap();
    }
    ARMED.with(|armed| armed.set(false));

    let total = allocations();
    let stats = cache.stats();
    let by_op: Vec<(&str, u64)> = OPS
        .iter()
        .copied()
        .zip(tally.0)
        .filter(|(_, n)| *n > 0)
        .collect();
    assert_eq!(
        total, 0,
        "allocations in the decode loop, by operation: {by_op:?}; {stats:?}"
    );

    // The loop did go everywhere it was meant to.
    cache.audit().unwrap();
    assert!(steps_with_a_token > 15_000, "{steps_with_a_token}");
    assert!(drafts > 1000, "{drafts}");
    assert_eq!(stats.rolled_back, 17 * u64::from(drafts));
    assert!(stats.blocks_sealed > 1000, "{stats:?}");
    assert!(stats.prefix_hit_blocks > 100, "{stats:?}");
    assert!(stats.dedup_at_seal > 100, "{stats:?}");
    assert!(stats.cow_copies > 100, "{stats:?}");
    assert!(stats.spilled > 50 && stats.restored > 20, "{stats:?}");
    assert!(stats.instant_drops > 0 && stats.dropped > 0, "{stats:?}");
    if !unified {
        assert!(
            stats.moved_to_tier1 > 50 && stats.promoted_from_tier1 > 0,
            "{stats:?}"
        );
    }
    assert_eq!(stats.io_errors, 0);
}

// One test function: the allocator's counter is per thread, and the two runs must not overlap
// in what they charge.
#[test]
fn the_decode_loop_does_not_allocate() {
    // The counter works: this allocation is seen.
    ARMED.with(|armed| armed.set(true));
    let probe = std::hint::black_box(vec![1u8; 100]);
    ARMED.with(|armed| armed.set(false));
    assert_eq!(allocations(), 1, "the counting allocator is not counting");
    drop(probe);
    ALLOCATIONS.with(|n| n.set(0));

    decode_loop(true);
    decode_loop(false);
}
