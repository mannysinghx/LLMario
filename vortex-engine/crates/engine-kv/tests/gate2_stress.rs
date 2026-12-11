//! Gate 2, part 1: "stress tests prove 0 leaked blocks".
//!
//! A seeded random mix of everything a scheduler does to the cache: sequences beginning on
//! shared and unshared prompts, prefill chunks, single decode tokens, forks, releases,
//! preemptions, watermark maintenance and I/O polling, on tiers small enough that blocks are
//! evicted, spilled to NVMe and read back all the time.
//!
//! After **every** operation the cache's full audit runs (`KvCache::audit`): every slot of every
//! tier owned exactly once, every pin matched by a sequence, no pinned or prefetching block
//! evictable. Sequences' KV bytes are checked against what was computed for their prefix. At
//! the end everything is released and the cache must be completely empty.

mod common;

use common::{Rng, Sim, SimOpts};
use engine_core::EngineError;
use engine_kv::KvStats;
use engine_kv::io::IoEngineKind;

fn exhausted(result: Result<(), EngineError>, context: &str) -> bool {
    match result {
        Ok(()) => false,
        Err(EngineError::KvExhausted { .. }) => true,
        Err(other) => panic!("{context}: {other}"),
    }
}

fn stress(opts: SimOpts, seed: u64, steps: usize) -> KvStats {
    let b = opts.block_tokens as usize;
    let max_blocks = opts.max_blocks_per_seq as usize;
    let mut sim = Sim::new(opts);
    let mut rng = Rng::new(seed);
    // Prompts that sequences share: 3 to 8 blocks, ending mid-block.
    let prompts: Vec<Vec<u32>> = (0..4)
        .map(|_| {
            let len = (3 + rng.below(6)) * b + rng.below(b);
            rng.tokens(len)
        })
        .collect();

    for step in 0..steps {
        let context = format!("seed {seed}, step {step}");
        sim.cache.advance_tick();
        let roll = rng.below(100);
        let live = sim.seqs.len();
        match roll {
            // Begin: a prefix of a shared prompt, sometimes with a private continuation.
            0..=17 => {
                let base = &prompts[rng.below(prompts.len())];
                let mut prompt = base[..1 + rng.below(base.len())].to_vec();
                if rng.below(3) == 0 {
                    let extra = rng.below(2 * b);
                    prompt.extend(rng.tokens(extra));
                }
                match sim.begin(&prompt) {
                    Ok(_) | Err(EngineError::KvExhausted { .. }) => {}
                    Err(other) => panic!("{context}: begin: {other}"),
                }
            }
            // Feed: the next prefill chunk, or one decode token.
            18..=62 if live > 0 => {
                let i = rng.below(live);
                if !sim.ready(i) {
                    sim.cache.wait_io().unwrap();
                    assert!(sim.ready(i), "{context}: a restore did not complete");
                }
                if sim.seqs[i].tokens.len() / b + 4 > max_blocks {
                    sim.release(i);
                } else {
                    let tokens: Vec<u32> = if sim.seqs[i].todo.is_empty() {
                        vec![rng.token()]
                    } else {
                        let n = (1 + rng.below(3 * b)).min(sim.seqs[i].todo.len());
                        sim.seqs[i].todo.drain(..n).collect()
                    };
                    if exhausted(sim.feed(i, &tokens), &context) {
                        // What a scheduler does: let demotions finish and try again ...
                        sim.cache.maintain().unwrap();
                        sim.cache.wait_io().unwrap();
                        if exhausted(sim.feed(i, &tokens), &context) {
                            // ... and if tier 0 is still full of pinned blocks, preempt.
                            sim.release(i);
                        }
                    }
                }
            }
            63..=70 if live > 0 => {
                let i = rng.below(live);
                match sim.fork(i) {
                    Ok(_) | Err(EngineError::KvExhausted { .. }) => {}
                    Err(other) => panic!("{context}: fork: {other}"),
                }
            }
            71..=84 if live > 0 => sim.release(rng.below(live)),
            85..=92 => {
                sim.cache.maintain().unwrap();
            }
            93..=96 => sim.cache.poll_io().unwrap(),
            _ => sim.verify_all(),
        }
        sim.audit(&context);
        if step % 16 == 0 && !sim.seqs.is_empty() {
            let i = rng.below(sim.seqs.len());
            if sim.ready(i) {
                sim.verify(i);
            }
        }
    }

    // Wind down. Nothing may be left behind.
    sim.verify_all();
    sim.release_all();
    sim.cache.wait_io().unwrap();
    sim.audit("after releasing everything");
    let usage = sim.cache.usage();
    assert_eq!(usage.sequences, 0);
    assert_eq!(usage.io_pending, 0);
    assert_eq!(
        usage.blocks,
        usage.cached.iter().sum::<u32>(),
        "seed {seed}: with no sequence alive, every remaining block must be a cached one: \
         {usage:?}"
    );
    sim.cache.clear_cached();
    sim.cache
        .audit_empty()
        .unwrap_or_else(|leak| panic!("seed {seed}: leaked: {leak}"));
    sim.cache.stats()
}

const SEEDS: [u64; 4] = [1, 2, 3, 0xC0FFEE];
const STEPS: usize = 2500;

/// Runs every seed and returns the summed counters, so that a configuration can assert that
/// the paths it exists to exercise were actually taken.
fn stress_all(opts: SimOpts) -> KvStats {
    let mut total = KvStats::default();
    for seed in SEEDS {
        let stats = stress(opts.clone(), seed, STEPS);
        total.prefix_hit_blocks += stats.prefix_hit_blocks;
        total.dedup_at_seal += stats.dedup_at_seal;
        total.private_seals += stats.private_seals;
        total.blocks_sealed += stats.blocks_sealed;
        total.cow_copies += stats.cow_copies;
        total.moved_to_tier1 += stats.moved_to_tier1;
        total.promoted_from_tier1 += stats.promoted_from_tier1;
        total.spilled += stats.spilled;
        total.restored += stats.restored;
        total.instant_drops += stats.instant_drops;
        total.dropped += stats.dropped;
        total.io_errors += stats.io_errors;
    }
    assert!(total.blocks_sealed > 300, "{total:?}");
    assert!(total.prefix_hit_blocks > 100, "{total:?}");
    assert!(total.dedup_at_seal > 0, "{total:?}");
    assert!(total.cow_copies > 10, "{total:?}");
    assert_eq!(total.io_errors, 0, "{total:?}");
    total
}

fn small() -> SimOpts {
    SimOpts {
        t0_slots: 24,
        max_sequences: 6,
        max_blocks_per_seq: 14,
        max_unsealed_tokens: 4 * 32,
        ..SimOpts::default()
    }
}

#[test]
fn unified_memory_without_nvme() {
    let stats = stress_all(small());
    assert!(
        stats.dropped > 100,
        "evictions must have happened: {stats:?}"
    );
    assert_eq!(stats.spilled + stats.restored + stats.moved_to_tier1, 0);
}

#[test]
fn unified_memory_with_nvme() {
    let stats = stress_all(SimOpts {
        nvme_slots: 40,
        ..small()
    });
    assert!(stats.spilled > 50, "{stats:?}");
    assert!(stats.restored > 20, "{stats:?}");
    assert!(stats.instant_drops > 0, "{stats:?}");
    assert!(
        stats.dropped > 0,
        "the small NVMe tier must have overflowed: {stats:?}"
    );
}

#[test]
fn unified_memory_with_nvme_32_token_blocks_buffered() {
    let stats = stress_all(SimOpts {
        block_tokens: 32,
        nvme_slots: 40,
        direct_io: false,
        ..small()
    });
    assert!(stats.spilled > 50 && stats.restored > 20, "{stats:?}");
}

#[test]
fn device_memory_with_host_tier_and_nvme() {
    let stats = stress_all(SimOpts {
        unified: false,
        t0_slots: 20,
        tier1_slots: 10,
        nvme_slots: 30,
        ..small()
    });
    assert!(stats.moved_to_tier1 > 50, "{stats:?}");
    assert!(stats.promoted_from_tier1 > 10, "{stats:?}");
    assert!(stats.spilled > 50 && stats.restored > 20, "{stats:?}");
}

#[test]
fn device_memory_with_host_tier_without_nvme() {
    let stats = stress_all(SimOpts {
        unified: false,
        t0_slots: 20,
        tier1_slots: 10,
        ..small()
    });
    assert!(stats.moved_to_tier1 > 50, "{stats:?}");
    assert!(stats.promoted_from_tier1 > 10, "{stats:?}");
    assert!(stats.dropped > 50, "{stats:?}");
    assert_eq!(stats.spilled + stats.restored, 0);
}

/// A slow NVMe tier relative to the pressure on it: one transfer at a time.
#[test]
fn nvme_with_an_io_depth_of_one() {
    for unified in [true, false] {
        let stats = stress_all(SimOpts {
            unified,
            tier1_slots: if unified { 0 } else { 8 },
            nvme_slots: 40,
            io_depth: 1,
            ..small()
        });
        assert!(stats.spilled > 20 && stats.restored > 10, "{stats:?}");
    }
}

// The io_uring engine. Docker's default seccomp profile forbids io_uring, so these do not run
// in the default CI container; run them with `cargo test -p engine-kv -- --ignored` where
// io_uring is allowed.

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs io_uring, which Docker's default seccomp profile forbids"]
fn io_uring_unified_memory_with_nvme() {
    let stats = stress_all(SimOpts {
        nvme_slots: 40,
        engine: IoEngineKind::Uring,
        ..small()
    });
    assert!(stats.spilled > 50 && stats.restored > 20, "{stats:?}");
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs io_uring, which Docker's default seccomp profile forbids"]
fn io_uring_device_memory_with_host_tier_and_nvme() {
    let stats = stress_all(SimOpts {
        unified: false,
        t0_slots: 20,
        tier1_slots: 10,
        nvme_slots: 30,
        engine: IoEngineKind::Uring,
        ..small()
    });
    assert!(stats.spilled > 50 && stats.restored > 20, "{stats:?}");
}

/// The platform default must be what the specification names: io_uring on Linux, the thread
/// pool on macOS. On Linux this fails (rather than falling back) where io_uring is forbidden.
#[cfg(target_os = "macos")]
#[test]
fn the_platform_engine_on_macos_is_the_thread_pool() {
    let sim = Sim::new(SimOpts {
        nvme_slots: 4,
        engine: IoEngineKind::Platform,
        ..small()
    });
    assert_eq!(
        sim.cache.io_engine_name(),
        Some("thread pool (pread/pwrite)")
    );
}
