//! Gate 2, part 3: "bit-exact KV round-trip through NVMe spill/restore", the watermarks, and
//! what happens when the disk is slow or fails.

mod common;

use common::{Faults, Rng, Sim, SimOpts, TestEngine, spill_everything};
use engine_core::{EngineError, Watermarks, ensure_direct_io_aligned};
use engine_kv::io::IoEngineKind;
use engine_kv::{BlockState, SeqStatus, Tier, flags};
use std::os::unix::fs::FileExt;
use std::sync::Arc;
use std::sync::atomic::Ordering;

const B: usize = 16;

/// Spills every block of several sequences to NVMe, checks what is in the file byte for byte,
/// reads everything back and checks it again.
fn round_trip(opts: SimOpts) {
    let b = opts.block_tokens as usize;
    let mut rng = Rng::new(21);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 48,
        nvme_slots: 128,
        max_blocks_per_seq: 48,
        watermarks: spill_everything(),
        ..opts
    });
    // Five sequences of 9 full blocks each; the first two share 4 blocks.
    let shared = rng.tokens(4 * b);
    let prompts: Vec<Vec<u32>> = (0..5)
        .map(|n| {
            let mut prompt = if n < 2 { shared.clone() } else { Vec::new() };
            let rest = 9 * b + 1 - prompt.len();
            prompt.extend(rng.tokens(rest));
            prompt
        })
        .collect();
    let mut expected: Vec<(u32, Vec<u8>)> = Vec::new(); // (block id, contents)
    for prompt in &prompts {
        let i = sim.run(prompt);
        for (block, &id) in sim.cache.blocks(sim.seqs[i].id).unwrap()[..9]
            .iter()
            .enumerate()
        {
            if !expected.iter().any(|(known, _)| *known == id) {
                expected.push((id, sim.expected_block(i, block)));
            }
        }
    }
    assert_eq!(expected.len(), 5 * 9 - 4);
    sim.verify_all();
    sim.release_all();

    // Everything cached leaves RAM.
    sim.drain_ram();
    sim.audit("after spilling");
    let usage = sim.cache.usage();
    assert_eq!((usage.tier0_used, usage.tier1_used), (0, 0), "{usage:?}");
    assert_eq!(usage.nvme_used as usize, expected.len());
    assert_eq!(sim.cache.stats().spilled as usize, expected.len());

    // What is in kv_cache.bin, read through a separate descriptor: each block is at its
    // `nvme_lba`, 4 KiB-aligned, bit for bit what was computed, padding included.
    let file = std::fs::File::open(sim.cache.nvme_path().unwrap()).unwrap();
    let slot_bytes = sim.cache.slot_bytes();
    let mut lbas = std::collections::HashSet::new();
    for (id, contents) in &expected {
        let meta = sim.cache.block_meta(*id);
        assert_eq!(meta.tier(), Tier::Nvme);
        assert_eq!(meta.state(), BlockState::Cached);
        assert!(meta.has(flags::MIRRORED_ON_NVME) && !meta.has(flags::DIRTY));
        ensure_direct_io_aligned("nvme_lba", meta.nvme_lba).unwrap();
        assert!(meta.nvme_lba >= 4096, "the first 4 KiB are the header");
        assert!(lbas.insert(meta.nvme_lba), "two blocks at one offset");
        let mut on_disk = vec![0u8; slot_bytes];
        file.read_exact_at(&mut on_disk, meta.nvme_lba).unwrap();
        assert!(on_disk == *contents, "block {id} differs on disk");
    }

    // Tier 0 is now reused for something else entirely, so a restore cannot succeed by finding
    // stale bytes still lying in a slot.
    let filler = sim.run(&rng.tokens(44 * b));
    sim.release(filler);
    sim.drain_ram();

    // Every sequence comes back from NVMe.
    for prompt in &prompts {
        let i = sim.begin(prompt).unwrap();
        assert_eq!(sim.seqs[i].matched, 9 * b, "all 9 blocks are found on NVMe");
        assert_eq!(sim.status(i), SeqStatus::Restoring);
    }
    sim.audit("while restoring");
    sim.cache.wait_io().unwrap();
    for i in 0..prompts.len() {
        assert_eq!(sim.status(i), SeqStatus::Ready);
        sim.verify(i);
        sim.feed_todo(i, 512).unwrap();
    }
    assert_eq!(sim.cache.stats().restored as usize, expected.len());
    assert_eq!(sim.cache.stats().io_errors, 0);
    sim.verify_all();
    sim.audit("after restoring");

    // A restored block keeps its copy on NVMe, so letting it go again costs no write.
    let spilled_before = sim.cache.stats().spilled;
    sim.release_all();
    sim.drain_ram();
    let stats = sim.cache.stats();
    assert!(stats.instant_drops as usize >= expected.len(), "{stats:?}");
    assert_eq!(
        stats.spilled, spilled_before,
        "no block was written a second time"
    );
    assert_eq!(sim.cache.usage().nvme_used as usize, expected.len() + 44);
    sim.cache.clear_cached();
    sim.cache.audit_empty().unwrap();
}

#[test]
fn round_trip_unified_direct_io() {
    round_trip(SimOpts::default());
}

#[test]
fn round_trip_unified_buffered_io() {
    round_trip(SimOpts {
        direct_io: false,
        ..SimOpts::default()
    });
}

#[test]
fn round_trip_32_token_blocks() {
    round_trip(SimOpts {
        block_tokens: 32,
        block_bytes: 32 * 300,
        ..SimOpts::default()
    });
}

/// Device memory: blocks go tier 0 -> tier 1 -> NVMe, and come back through a staging buffer.
#[test]
fn round_trip_device_memory_through_tier1_and_staging() {
    round_trip(SimOpts {
        unified: false,
        tier1_slots: 32,
        io_depth: 4,
        ..SimOpts::default()
    });
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs io_uring, which Docker's default seccomp profile forbids"]
fn round_trip_io_uring() {
    for unified in [true, false] {
        round_trip(SimOpts {
            unified,
            tier1_slots: if unified { 0 } else { 32 },
            engine: IoEngineKind::Uring,
            ..SimOpts::default()
        });
    }
}

/// The default watermarks, with numbers: 20 slots, so high (85 %) is 17 and low (70 %) is 14.
#[test]
fn watermarks_start_at_high_and_stop_at_low() {
    let mut rng = Rng::new(22);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 20,
        nvme_slots: 40,
        ..SimOpts::default()
    });
    assert_eq!(sim.cache.config().watermarks, Watermarks::default());

    // 16 cached blocks: 80 %, under the high mark. Maintenance leaves them alone.
    let i = sim.run(&rng.tokens(16 * B + 1));
    sim.release(i);
    assert_eq!(sim.cache.usage().cached, [16, 0, 0]);
    let report = sim.cache.maintain().unwrap();
    assert_eq!(report, Default::default());
    sim.cache.wait_io().unwrap();
    assert_eq!(sim.cache.usage().tier0_used, 16);

    // 2 more: 18 of 20 is 90 %, over the high mark. Demotion runs down to the low mark, 14:
    // 4 writes are started, and the count already "on their way out" stops a fifth.
    let j = sim.run(&rng.tokens(2 * B + 1));
    sim.release(j);
    assert_eq!(sim.cache.usage().tier0_used, 18);
    let report = sim.cache.maintain().unwrap();
    assert_eq!(report.spills_started, 4);
    assert_eq!(
        sim.cache.maintain().unwrap().spills_started,
        0,
        "no overshoot"
    );
    sim.audit("with writes in flight");
    sim.cache.wait_io().unwrap();
    let usage = sim.cache.usage();
    assert_eq!((usage.tier0_used, usage.nvme_used), (14, 4));
    assert_eq!(usage.cached, [14, 0, 4]);
    // Leaf-first: the 4 that went are the deepest blocks of the long chain.
    let i = sim
        .begin(&sim_prompt_again(&mut Rng::new(22), 16 * B + 1))
        .unwrap();
    let ids = sim.cache.blocks(sim.seqs[i].id).unwrap().to_vec();
    let tiers: Vec<Tier> = ids
        .iter()
        .map(|&id| sim.cache.block_meta(id).tier())
        .collect();
    assert_eq!(tiers[..12], [Tier::Gpu; 12]);
    assert_eq!(tiers[12..], [Tier::Nvme; 4]);
    sim.verify_all();
}

/// The tokens `Rng::new(seed).tokens(count)` produced the first time.
fn sim_prompt_again(rng: &mut Rng, count: usize) -> Vec<u32> {
    rng.tokens(count)
}

/// At the critical mark, blocks that are already on NVMe are dropped from RAM at once, with no
/// write; and an append that needs room takes it the same way.
#[test]
fn mirrored_blocks_are_dropped_instantly() {
    let mut rng = Rng::new(23);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 20,
        nvme_slots: 40,
        watermarks: spill_everything(),
        ..SimOpts::default()
    });
    let prompt = rng.tokens(12 * B + 1);
    let i = sim.run(&prompt);
    sim.release(i);
    sim.drain_ram();
    // Bring the 12 blocks back: now in tier 0 and mirrored.
    let i = sim.run(&prompt);
    assert_eq!(sim.seqs[i].matched, 12 * B);
    sim.release(i);
    assert_eq!(sim.cache.usage().cached, [12, 0, 0]);
    let writes = sim.cache.stats().spilled;

    // A sequence that needs 15 slots while 8 are free: 7 mirrored blocks are dropped on the
    // spot, inside `append`, without any I/O.
    let big = sim.begin(&rng.tokens(15 * B)).unwrap();
    let tokens: Vec<u32> = sim.seqs[big].todo.drain(..).collect();
    sim.feed(big, &tokens).unwrap();
    let stats = sim.cache.stats();
    assert_eq!(stats.instant_drops, 7);
    assert_eq!(stats.spilled, writes, "no write was needed");
    assert_eq!(sim.cache.usage().io_pending, 0);
    sim.verify(big);

    // The dropped blocks are still on NVMe and still found.
    sim.release(big);
    sim.drain_ram();
    let i = sim.begin(&prompt).unwrap();
    assert_eq!(sim.seqs[i].matched, 12 * B);
    sim.verify_all();
    sim.audit("after instant drops");
}

/// When `kv_cache.bin` is full, a mirror held by a block that is in RAM anyway is given up
/// before any block that lives only on NVMe is deleted.
#[test]
fn a_full_nvme_tier_gives_up_mirrors_before_data() {
    let mut rng = Rng::new(24);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 12,
        nvme_slots: 6,
        max_blocks_per_seq: 12,
        watermarks: spill_everything(),
        ..SimOpts::default()
    });
    let first = rng.tokens(3 * B + 1);
    let second = rng.tokens(3 * B + 1);
    for prompt in [&first, &second] {
        let i = sim.run(prompt);
        sim.release(i);
    }
    sim.drain_ram();
    assert_eq!(sim.cache.usage().nvme_used, 6, "the NVMe tier is full");

    // `first` comes back to RAM and is held; its 3 NVMe slots are now mirrors.
    let held = sim.run(&first);
    // A third chain needs NVMe slots. It takes the mirrors, not `second`'s only copies.
    let third = rng.tokens(3 * B + 1);
    let i = sim.run(&third);
    sim.release(i);
    sim.drain_ram();
    assert_eq!(sim.cache.stats().dropped, 0, "nothing was deleted");
    assert_eq!(sim.cache.usage().nvme_used, 6);
    sim.verify(held);
    for &id in &sim.cache.blocks(sim.seqs[held].id).unwrap()[..3] {
        let meta = sim.cache.block_meta(id);
        assert!(!meta.has(flags::MIRRORED_ON_NVME) && meta.has(flags::DIRTY));
        assert_eq!(meta.nvme_lba, 0);
    }
    for prompt in [&second, &third] {
        let i = sim.begin(prompt).unwrap();
        assert_eq!(sim.seqs[i].matched, 3 * B);
    }
    sim.verify_all();

    // With every slot holding the only copy of a block, the next spill deletes the block that
    // is next in eviction order.
    sim.release_all();
    sim.drain_ram();
    assert_eq!(sim.cache.stats().dropped, 3);
    assert_eq!(sim.cache.usage().nvme_used, 6);
    sim.audit("after overflowing the NVMe tier");
}

fn held_sim(opts: SimOpts) -> (Sim, Arc<Faults>) {
    let faults = Arc::new(Faults::default());
    let for_engine = Arc::clone(&faults);
    let sim = Sim::with_engine_wrapper(opts, move |engine| TestEngine::wrap(engine, for_engine));
    (sim, faults)
}

/// Invariant 4 for `Prefetching`: while a block is being read back it is never evicted and its
/// reserved slot is never handed out, whatever else needs room.
#[test]
fn prefetching_blocks_are_never_evicted() {
    for unified in [true, false] {
        let mut rng = Rng::new(25);
        let (mut sim, faults) = held_sim(SimOpts {
            unified,
            t0_slots: 12,
            tier1_slots: if unified { 0 } else { 6 },
            nvme_slots: 30,
            max_blocks_per_seq: 12,
            watermarks: spill_everything(),
            ..SimOpts::default()
        });
        let prompt = rng.tokens(5 * B + 1);
        let i = sim.run(&prompt);
        sim.release(i);
        sim.drain_ram();

        // Start the restore, and keep its reads from completing.
        faults.hold.store(true, Ordering::Relaxed);
        let waiting = sim.begin(&prompt).unwrap();
        assert_eq!(sim.seqs[waiting].matched, 5 * B);
        let ids = sim.cache.blocks(sim.seqs[waiting].id).unwrap().to_vec();
        for &id in &ids {
            assert_eq!(sim.cache.block_meta(id).state(), BlockState::Prefetching);
        }
        assert_eq!(
            sim.cache.usage().tier0_used,
            5,
            "5 slots are reserved for the restore"
        );

        // Pressure: another sequence takes everything else, and is then refused.
        let greedy = sim.begin(&rng.tokens(12 * B)).unwrap();
        let mut fed = 0;
        loop {
            let chunk = rng.tokens(B);
            match sim.feed(greedy, &chunk) {
                Ok(()) => fed += 1,
                Err(EngineError::KvExhausted { .. }) => break,
                Err(other) => panic!("{other}"),
            }
        }
        assert_eq!(fed, 7, "12 slots less the 5 reserved");
        for _ in 0..5 {
            sim.cache.maintain().unwrap();
            sim.cache.poll_io().unwrap();
            sim.audit("under pressure with a restore held");
        }
        for &id in &ids {
            let meta = sim.cache.block_meta(id);
            assert_eq!(meta.state(), BlockState::Prefetching);
            assert_eq!(meta.refs(), 1);
        }
        assert_eq!(sim.status(waiting), SeqStatus::Restoring);

        // A second sequence may join the wait, and one of the two may give up, without
        // disturbing the restore.
        let joined = sim.begin(&prompt).unwrap();
        assert_eq!(sim.seqs[joined].matched, 5 * B);
        assert_eq!(sim.cache.block_meta(ids[0]).refs(), 2);
        sim.audit("two waiters");

        faults.hold.store(false, Ordering::Relaxed);
        sim.cache.wait_io().unwrap();
        assert_eq!(sim.status(waiting), SeqStatus::Ready);
        assert_eq!(sim.status(joined), SeqStatus::Ready);
        sim.verify(waiting);
        sim.verify(joined);
        sim.verify(greedy);
        sim.audit("after the restore");
    }
}

/// A sequence gives up while its blocks are still being read, and a block is pinned while it is
/// still being written. Neither may lose or leak anything.
#[test]
fn releases_and_pins_during_transfers() {
    for unified in [true, false] {
        let mut rng = Rng::new(26);
        let (mut sim, faults) = held_sim(SimOpts {
            unified,
            t0_slots: 16,
            tier1_slots: if unified { 0 } else { 8 },
            nvme_slots: 30,
            max_blocks_per_seq: 12,
            watermarks: spill_everything(),
            ..SimOpts::default()
        });
        let prompt = rng.tokens(4 * B + 1);
        let i = sim.run(&prompt);
        sim.release(i);

        // Writes are started and held; the blocks are `Evicting`.
        faults.hold.store(true, Ordering::Relaxed);
        for _ in 0..4 {
            sim.cache.maintain().unwrap();
        }
        assert!(sim.cache.usage().io_pending > 0);
        sim.audit("writes held");
        // A sequence pins them while they are being written: the data is still in RAM, so it
        // is ready at once and correct.
        let i = sim.begin(&prompt).unwrap();
        assert_eq!(sim.seqs[i].matched, 4 * B);
        assert_eq!(sim.status(i), SeqStatus::Ready);
        sim.verify(i);
        sim.audit("pinned while evicting");
        faults.hold.store(false, Ordering::Relaxed);
        sim.cache.wait_io().unwrap();
        sim.audit("writes done");
        // They stayed in tier 0 (pinned) and gained a mirror.
        for &id in &sim.cache.blocks(sim.seqs[i].id).unwrap()[..4] {
            let meta = sim.cache.block_meta(id);
            assert_eq!((meta.tier(), meta.state()), (Tier::Gpu, BlockState::Active));
        }
        sim.verify(i);
        sim.release(i);
        sim.drain_ram();

        // Now the other way: begin a restore, and release the sequence before it completes.
        faults.hold.store(true, Ordering::Relaxed);
        let i = sim.begin(&prompt).unwrap();
        assert_eq!(sim.status(i), SeqStatus::Restoring);
        sim.cache.poll_io().unwrap();
        sim.release(i);
        sim.audit("released while restoring");
        faults.hold.store(false, Ordering::Relaxed);
        sim.cache.wait_io().unwrap();
        sim.audit("orphaned restore done");
        // The blocks arrived anyway and are cached in tier 0, intact.
        assert_eq!(sim.cache.usage().cached[0], 4);
        let i = sim.run(&prompt);
        sim.verify(i);
        sim.release_all();
        sim.cache.clear_cached();
        sim.cache.audit_empty().unwrap();
    }
}

/// A failed write loses nothing: the block stays in RAM and can be written again.
#[test]
fn a_failed_write_leaves_the_block_in_ram() {
    let mut rng = Rng::new(27);
    let (mut sim, faults) = held_sim(SimOpts {
        t0_slots: 16,
        nvme_slots: 30,
        watermarks: spill_everything(),
        ..SimOpts::default()
    });
    let prompt = rng.tokens(6 * B + 1);
    let i = sim.run(&prompt);
    sim.release(i);

    faults.fail_writes.store(2, Ordering::Relaxed);
    sim.cache.maintain().unwrap();
    let err = sim.cache.wait_io().unwrap_err();
    assert!(matches!(err, EngineError::Io { op: "write", .. }), "{err}");
    assert!(err.to_string().contains("kv_cache.bin"), "{err}");
    sim.audit("after failed writes");
    let usage = sim.cache.usage();
    assert_eq!(sim.cache.stats().io_errors, 2);
    assert_eq!(
        usage.cached[0] + usage.cached[2],
        6,
        "no block was lost: {usage:?}"
    );
    assert_eq!(usage.cached[0], 2, "the two failed blocks are still in RAM");
    assert_eq!(usage.nvme_used, 4, "their NVMe slots were returned");

    // The next attempt succeeds, and the data is intact.
    sim.drain_ram();
    let i = sim.run(&prompt);
    assert_eq!(sim.seqs[i].matched, 6 * B);
    sim.verify(i);
    sim.release_all();
    sim.cache.clear_cached();
    sim.cache.audit_empty().unwrap();
}

/// A failed read cannot be papered over: the sequences waiting for the block are told, the
/// block is never served, and nothing leaks.
#[test]
fn a_failed_read_fails_its_sequences_and_nothing_else() {
    for unified in [true, false] {
        let mut rng = Rng::new(28);
        let (mut sim, faults) = held_sim(SimOpts {
            unified,
            t0_slots: 16,
            tier1_slots: if unified { 0 } else { 8 },
            nvme_slots: 30,
            watermarks: spill_everything(),
            ..SimOpts::default()
        });
        let doomed = rng.tokens(3 * B + 1);
        let healthy = rng.tokens(3 * B + 1);
        for prompt in [&doomed, &healthy] {
            let i = sim.run(prompt);
            sim.release(i);
        }
        sim.drain_ram();

        // Two sequences wait for `doomed`; its reads are held, then one of them fails.
        faults.hold.store(true, Ordering::Relaxed);
        let a = sim.begin(&doomed).unwrap();
        let b = sim.begin(&doomed).unwrap();
        faults.fail_reads.store(1, Ordering::Relaxed);
        faults.hold.store(false, Ordering::Relaxed);
        let err = sim.cache.wait_io().unwrap_err();
        assert!(matches!(err, EngineError::Io { op: "read", .. }), "{err}");
        sim.audit("after a failed read");
        assert_eq!(sim.status(a), SeqStatus::Failed);
        assert_eq!(sim.status(b), SeqStatus::Failed);
        assert_eq!(sim.cache.stats().io_errors, 1);

        // The other chain is untouched.
        let h = sim.begin(&healthy).unwrap();
        sim.cache.wait_io().unwrap();
        sim.verify(h);

        // Releasing the failed sequences frees the bad block; its chain is cut there.
        let (a_id, b_id) = (sim.seqs[a].id, sim.seqs[b].id);
        sim.cache.release(a_id).unwrap();
        sim.audit("one waiter left");
        sim.cache.release(b_id).unwrap();
        sim.audit("failed sequences released");
        sim.seqs.retain(|seq| seq.id != a_id && seq.id != b_id);

        // Starting over recomputes from the failed block on, and is correct.
        let again = sim.begin(&doomed).unwrap();
        assert!(
            sim.seqs[again].matched < 3 * B,
            "the failed block is not served"
        );
        sim.cache.wait_io().unwrap();
        assert_eq!(sim.status(again), SeqStatus::Ready);
        sim.feed_todo(again, 512).unwrap();
        sim.verify_all();
        sim.release_all();
        sim.cache.wait_io().unwrap();
        sim.cache.clear_cached();
        sim.cache.audit_empty().unwrap();
    }
}

/// Dropping a cache with transfers in flight waits for them: nothing may write into freed
/// memory, and the scratch file goes away.
#[test]
fn dropping_the_cache_with_io_in_flight_is_safe() {
    let mut rng = Rng::new(29);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 32,
        nvme_slots: 64,
        io_depth: 16,
        watermarks: spill_everything(),
        ..SimOpts::default()
    });
    let i = sim.run(&rng.tokens(24 * B + 1));
    sim.release(i);
    sim.cache.maintain().unwrap();
    assert!(sim.cache.usage().io_pending > 0);
    let path = sim.cache.nvme_path().unwrap().to_path_buf();
    assert!(path.exists());
    drop(sim);
    assert!(
        !path.exists(),
        "kv_cache.bin is scratch and is deleted with the cache"
    );
}

#[test]
fn configurations_that_cannot_work_are_refused() {
    use engine_kv::{HashDomain, HostTier0, KvCache, KvConfig, NvmeConfig};
    let dir = tempfile::tempdir().unwrap();
    let base = || KvConfig {
        block_tokens: 16,
        block_bytes: 4096,
        tier1_slots: 0,
        pin_tier1: false,
        nvme: None,
        max_sequences: 2,
        max_blocks_per_seq: 8,
        max_unsealed_tokens: 64,
        watermarks: Watermarks::default(),
    };
    let nvme = |name: &str| NvmeConfig {
        path: dir.path().join(name),
        slots: 4,
        direct_io: true,
        engine: IoEngineKind::ThreadPool,
        io_depth: 2,
        io_threads: 1,
    };
    let domain = HashDomain::new(1, 1, 0, 1);
    let build = |cfg: KvConfig, tier0: HostTier0| KvCache::new(cfg, domain, tier0).map(|_| ());
    let unified = || HostTier0::unified(4, 4096).unwrap();
    let config_error = |result: Result<(), EngineError>, what: &str| match result {
        Err(EngineError::Config(_)) => {}
        other => panic!("{what}: expected a configuration error, got {other:?}"),
    };

    build(base(), unified()).unwrap();
    config_error(
        build(
            KvConfig {
                block_tokens: 24,
                ..base()
            },
            unified(),
        ),
        "block size",
    );
    config_error(
        build(
            KvConfig {
                block_bytes: 0,
                ..base()
            },
            unified(),
        ),
        "empty blocks",
    );
    config_error(
        build(
            KvConfig {
                block_bytes: 8192,
                ..base()
            },
            unified(),
        ),
        "tier 0 built for another block size",
    );
    config_error(
        build(
            KvConfig {
                max_sequences: 0,
                ..base()
            },
            unified(),
        ),
        "no sequences",
    );
    config_error(
        build(
            KvConfig {
                max_blocks_per_seq: 65_536,
                ..base()
            },
            unified(),
        ),
        "deeper than tree_depth can count",
    );
    config_error(
        build(
            KvConfig {
                max_unsealed_tokens: 15,
                ..base()
            },
            unified(),
        ),
        "less than a block unsealed",
    );
    config_error(
        build(
            KvConfig {
                watermarks: Watermarks {
                    low_pct: 90,
                    high_pct: 80,
                    critical_pct: 95,
                },
                ..base()
            },
            unified(),
        ),
        "watermarks out of order",
    );
    // Device memory cannot be read or written by the disk directly: it needs a host tier.
    config_error(
        build(
            KvConfig {
                nvme: Some(nvme("a.bin")),
                ..base()
            },
            HostTier0::discrete(4, 4096).unwrap(),
        ),
        "NVMe under device memory without tier 1",
    );
    build(
        KvConfig {
            nvme: Some(nvme("b.bin")),
            tier1_slots: 2,
            ..base()
        },
        HostTier0::discrete(4, 4096).unwrap(),
    )
    .unwrap();
    // io_uring is never silently replaced by the thread pool.
    let uring = build(
        KvConfig {
            nvme: Some(NvmeConfig {
                engine: IoEngineKind::Uring,
                ..nvme("c.bin")
            }),
            ..base()
        },
        unified(),
    );
    if cfg!(target_os = "macos") {
        assert!(
            matches!(uring, Err(EngineError::Unsupported(_))),
            "{uring:?}"
        );
    } else if let Err(e) = uring {
        assert!(
            matches!(
                e,
                EngineError::Backend {
                    backend: "io_uring",
                    ..
                }
            ),
            "{e}"
        );
    }
    assert!(
        std::fs::read_dir(dir.path()).unwrap().next().is_none(),
        "no file is left behind"
    );
}
