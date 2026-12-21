//! Gate 2, part 2: "prefix deduplication on shared prompts", and copy-on-write forking.

mod common;

use common::{Rng, Sim, SimOpts};
use engine_core::EngineError;
use engine_kv::{BlockState, HashDomain, SeqStatus, Tier};

const B: usize = 16;

/// Gate 4's workload in miniature: 8 requests, one after another, that share a 4096-token
/// system prompt. The prompt must be computed and stored once.
#[test]
fn a_shared_system_prompt_is_stored_once() {
    let mut rng = Rng::new(11);
    let system = rng.tokens(4096);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 400,
        max_blocks_per_seq: 300,
        ..SimOpts::default()
    });

    let mut prompts = Vec::new();
    for _ in 0..8 {
        let mut prompt = system.clone();
        prompt.extend(rng.tokens(40)); // each user's own question
        prompts.push(prompt);
    }
    for (n, prompt) in prompts.iter().enumerate() {
        let i = sim.begin(prompt).unwrap();
        let expected = if n == 0 { 0 } else { 4096 };
        assert_eq!(sim.seqs[i].matched, expected, "request {n}");
        assert!(sim.ready(i));
        sim.feed_todo(i, 512).unwrap();
        sim.audit("after a request");
    }

    // All 8 point at the same 256 blocks, in the same tier-0 slots.
    let first_blocks = sim.cache.blocks(sim.seqs[0].id).unwrap()[..256].to_vec();
    let first_table = sim.cache.block_table(sim.seqs[0].id).unwrap()[..256].to_vec();
    for seq in &sim.seqs[1..] {
        assert_eq!(sim.cache.blocks(seq.id).unwrap()[..256], first_blocks[..]);
        assert_eq!(
            sim.cache.block_table(seq.id).unwrap()[..256],
            first_table[..]
        );
    }
    for &id in &first_blocks {
        let meta = sim.cache.block_meta(id);
        assert_eq!(meta.refs(), 8);
        assert_eq!(meta.state(), BlockState::Active);
        assert_eq!(meta.tier(), Tier::Gpu);
    }
    // 256 shared blocks, plus per request: 2 sealed blocks of its own text and one tail
    // (4136 tokens = 258 full blocks and 8 tokens).
    let usage = sim.cache.usage();
    assert_eq!(usage.blocks, 256 + 8 * 3);
    assert_eq!(usage.tier0_used, 256 + 8 * 3);
    let stats = sim.cache.stats();
    assert_eq!(stats.prefix_hit_blocks, 7 * 256);
    assert_eq!(stats.blocks_sealed, 256 + 8 * 2);
    sim.verify_all();

    // Without sharing this would need 8 * 259 = 2072 blocks; tier 0 has 400.
    sim.release_all();
    sim.cache.clear_cached();
    sim.cache.audit_empty().unwrap();
}

/// The harder case: the 8 requests arrive together, so none finds the prompt cached and all
/// start computing it. As each block is sealed it is merged with the copy that got there first.
#[test]
fn simultaneous_prefill_of_the_same_prompt_merges_at_seal() {
    let mut rng = Rng::new(12);
    let system = rng.tokens(4096);
    let mut sim = Sim::new(SimOpts {
        // 256 shared blocks + 8 chunks of 32 blocks in flight + tails.
        t0_slots: 256 + 8 * 32 + 16,
        max_blocks_per_seq: 300,
        ..SimOpts::default()
    });
    for n in 0..8 {
        let mut prompt = system.clone();
        prompt.extend(rng.tokens(5 + n));
        let i = sim.begin(&prompt).unwrap();
        assert_eq!(sim.seqs[i].matched, 0, "nothing is cached yet");
    }
    // Chunked prefill, 512 tokens per sequence per batch (CLAUDE.md §7, Phase 4).
    for chunk in 0..8 {
        for i in 0..8 {
            let tokens: Vec<u32> = sim.seqs[i].todo.drain(..512).collect();
            sim.append(i, &tokens).unwrap();
        }
        // All 8 now hold their own copy of this chunk's 32 blocks.
        assert_eq!(sim.cache.usage().tier0_used, chunk * 32 + 8 * 32);
        for i in 0..8 {
            sim.commit(i, 512).unwrap();
            sim.audit("after a commit");
        }
        // One copy is left.
        assert_eq!(sim.cache.usage().tier0_used, (chunk + 1) * 32);
    }
    let stats = sim.cache.stats();
    assert_eq!(stats.dedup_at_seal, 7 * 256);
    assert_eq!(stats.private_seals, 0);
    let first = sim.cache.blocks(sim.seqs[0].id).unwrap().to_vec();
    for seq in &sim.seqs[1..] {
        assert_eq!(sim.cache.blocks(seq.id).unwrap()[..256], first[..256]);
    }
    for i in 0..8 {
        sim.feed_todo(i, 512).unwrap();
    }
    assert_eq!(sim.cache.usage().blocks, 256 + 8);
    sim.verify_all();
    sim.release_all();
    sim.cache.clear_cached();
    sim.cache.audit_empty().unwrap();
}

#[test]
fn only_equal_prefixes_share() {
    let mut rng = Rng::new(13);
    let base = rng.tokens(10 * B + 3);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 64,
        ..SimOpts::default()
    });
    let a = sim.run(&base);

    // Same first 6 blocks, then one different token in block 6.
    let mut diverging = base.clone();
    diverging[6 * B + 5] ^= 1;
    let d = sim.begin(&diverging).unwrap();
    assert_eq!(sim.seqs[d].matched, 6 * B);
    sim.feed_todo(d, 512).unwrap();

    // The same tokens as blocks 2.. of `base`, but at the start: a different prefix, no sharing.
    let shifted = base[2 * B..].to_vec();
    let s = sim.begin(&shifted).unwrap();
    assert_eq!(sim.seqs[s].matched, 0);
    sim.feed_todo(s, 512).unwrap();

    // A prompt that is exactly 4 cached blocks long still leaves a block to compute, because
    // its last token must be run to produce the first output.
    let exact = sim.begin(&base[..4 * B]).unwrap();
    assert_eq!(sim.seqs[exact].matched, 3 * B);
    // One token more, and all 4 blocks are reused.
    let plus_one = sim.begin(&base[..4 * B + 1]).unwrap();
    assert_eq!(sim.seqs[plus_one].matched, 4 * B);

    let blocks = |sim: &Sim, i: usize| sim.cache.blocks(sim.seqs[i].id).unwrap().to_vec();
    assert_eq!(blocks(&sim, a)[..6], blocks(&sim, d)[..6]);
    for block in 6..10 {
        assert_ne!(blocks(&sim, a)[block], blocks(&sim, d)[block]);
    }
    assert!(
        blocks(&sim, s)
            .iter()
            .all(|id| !blocks(&sim, a).contains(id))
    );
    sim.verify_all();
    sim.audit("after diverging");
}

/// Different salts are different tenants: nothing is shared, so one cannot detect the other's
/// prompts by timing (the owner's decision of 2026-12-10).
#[test]
fn caches_with_different_salts_never_share() {
    let tokens = Rng::new(14).tokens(5 * B + 1);
    let single = HashDomain::new(1, 2, 3, HashDomain::SINGLE_USER_SALT);
    let tenant_a = HashDomain::new(1, 2, 3, 0xAAAA);
    let tenant_b = HashDomain::new(1, 2, 3, 0xBBBB);
    let mut seen = std::collections::HashSet::new();
    for domain in [single, tenant_a, tenant_b] {
        let mut parent = domain.root(B as u32);
        assert!(seen.insert(parent), "roots differ");
        for block in tokens.chunks_exact(B) {
            parent = domain.chain(parent, block);
            assert!(seen.insert(parent), "no block hash is shared between salts");
        }
    }
}

#[test]
fn a_fork_shares_everything_and_copies_its_tail_on_write() {
    let mut rng = Rng::new(15);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 32,
        ..SimOpts::default()
    });
    // 2 full blocks and 5 tokens of a third.
    let a = sim.run(&rng.tokens(2 * B + 5));
    let before = sim.cache.usage();
    let f = sim.fork(a).unwrap();
    assert_eq!(
        sim.cache.usage().blocks,
        before.blocks,
        "a fork allocates nothing"
    );
    let table = |sim: &Sim, i: usize| sim.cache.block_table(sim.seqs[i].id).unwrap().to_vec();
    assert_eq!(table(&sim, a), table(&sim, f));
    let tail = sim.cache.blocks(sim.seqs[a].id).unwrap()[2];
    assert_eq!(sim.cache.block_meta(tail).refs(), 2);
    sim.verify_all();

    // The fork writes: it gets its own copy of the tail first.
    sim.feed(f, &[111]).unwrap();
    assert_eq!(sim.cache.stats().cow_copies, 1);
    assert_eq!(table(&sim, a)[..2], table(&sim, f)[..2]);
    assert_ne!(table(&sim, a)[2], table(&sim, f)[2]);
    assert_eq!(sim.cache.block_meta(tail).refs(), 1);
    sim.verify_all();

    // The original writes: it owns its tail alone now, so nothing is copied.
    sim.feed(a, &[222]).unwrap();
    assert_eq!(sim.cache.stats().cow_copies, 1);
    sim.verify_all();

    // They fill their third blocks with different tokens: two different sealed blocks.
    sim.feed(a, &rng.tokens(B)).unwrap();
    sim.feed(f, &rng.tokens(B)).unwrap();
    let (a_blocks, f_blocks) = (
        sim.cache.blocks(sim.seqs[a].id).unwrap().to_vec(),
        sim.cache.blocks(sim.seqs[f].id).unwrap().to_vec(),
    );
    assert_eq!(a_blocks[..2], f_blocks[..2]);
    assert_ne!(a_blocks[2], f_blocks[2]);
    assert_eq!(sim.cache.stats().dedup_at_seal, 0);
    sim.verify_all();
    sim.audit("after diverging forks");

    // Two forks that go on to write the same tokens end up sharing again.
    let g = sim.fork(a).unwrap();
    let same = rng.tokens(B);
    sim.feed(a, &same).unwrap();
    sim.feed(g, &same).unwrap();
    assert_eq!(sim.cache.stats().dedup_at_seal, 1);
    assert_eq!(
        sim.cache.blocks(sim.seqs[a].id).unwrap()[3],
        sim.cache.blocks(sim.seqs[g].id).unwrap()[3]
    );
    sim.verify_all();

    // Releasing a fork that still shares a tail must not free the tail under the other.
    let h = sim.fork(a).unwrap();
    sim.release(h);
    sim.feed(a, &[7]).unwrap();
    sim.verify_all();
    sim.release_all();
    sim.cache.clear_cached();
    sim.cache.audit_empty().unwrap();
}

/// Leaf-first LRU: a cached chain loses its deepest blocks first, so what is left is always a
/// usable prefix; and among equally deep blocks the least recently used goes first.
#[test]
fn eviction_cuts_chains_from_the_leaf_and_prefers_the_older() {
    let mut rng = Rng::new(16);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 20,
        max_blocks_per_seq: 20,
        ..SimOpts::default()
    });
    let old = rng.tokens(8 * B + 1);
    let recent = rng.tokens(8 * B + 1);
    sim.cache.advance_tick();
    let i = sim.run(&old);
    sim.release(i);
    sim.cache.advance_tick();
    let i = sim.run(&recent);
    sim.release(i);
    assert_eq!(sim.cache.usage().cached, [16, 0, 0]);

    // A new sequence needs 9 blocks; 4 slots are free, so 5 cached blocks must go.
    let i = sim.run(&rng.tokens(8 * B + 5));
    assert_eq!(sim.cache.stats().dropped, 5);
    sim.audit("after eviction");
    // Depth first, then age: the old chain lost blocks 8, 7 and 6, the recent one 8 and 7.
    let again = sim.begin(&old).unwrap();
    assert_eq!(sim.seqs[again].matched, 5 * B);
    let again = sim.begin(&recent).unwrap();
    assert_eq!(sim.seqs[again].matched, 6 * B);
    sim.verify(i);
}

/// Invariant 4, without NVMe: a pinned block is never evicted, however great the pressure. The
/// caller is told there is no room instead.
#[test]
fn pinned_blocks_are_never_evicted() {
    let mut rng = Rng::new(17);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 10,
        max_blocks_per_seq: 20,
        ..SimOpts::default()
    });
    let holder = sim.run(&rng.tokens(6 * B + 3)); // pins 7 of 10 slots
    let table = sim.cache.block_table(sim.seqs[holder].id).unwrap().to_vec();

    let other = sim.begin(&rng.tokens(10 * B)).unwrap();
    let chunk = rng.tokens(3 * B);
    sim.feed(other, &chunk).unwrap(); // the last 3 slots
    let before = sim.cache.usage();
    let err = sim.feed(other, &rng.tokens(2 * B)).unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::KvExhausted {
                tier: "tier 0",
                needed: 2,
                free: 0
            }
        ),
        "{err}"
    );
    assert_eq!(
        sim.cache.usage(),
        before,
        "a refused append changes nothing"
    );
    assert_eq!(sim.cache.len(sim.seqs[other].id).unwrap(), 3 * B as u64);
    sim.audit("after a refused append");

    // Every slot is pinned, so maintenance has nothing to evict and asks for a preemption.
    let report = sim.cache.maintain().unwrap();
    assert!(report.preempt_needed);
    assert_eq!(report.dropped, 0);
    assert_eq!(sim.cache.block_table(sim.seqs[holder].id).unwrap(), table);
    sim.verify(holder);

    // Preempting the other sequence frees its unsealed tail and leaves its sealed blocks
    // cached, which the next append may evict.
    sim.release(other);
    assert_eq!(sim.status(holder), SeqStatus::Ready);
    sim.feed(holder, &rng.tokens(3 * B)).unwrap();
    sim.verify(holder);
    assert!(!sim.cache.maintain().unwrap().preempt_needed || sim.cache.usage().cached[0] == 0);
}

#[test]
fn misuse_is_reported_not_absorbed() {
    let mut rng = Rng::new(18);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 16,
        max_sequences: 2,
        max_blocks_per_seq: 4,
        max_unsealed_tokens: 40,
        ..SimOpts::default()
    });
    let i = sim.begin(&rng.tokens(5)).unwrap();
    let id = sim.seqs[i].id;
    let protocol = |result: Result<(), EngineError>| {
        let err = result.unwrap_err();
        assert!(matches!(err, EngineError::Protocol(_)), "{err}");
    };
    // More slots asked for than tokens given; committing what was never appended.
    protocol(sim.cache.append(id, &[1, 2], &mut [0; 3]));
    protocol(sim.cache.commit(id, 1));
    // Too many tokens appended without a commit.
    protocol(sim.cache.append(id, &[0; 41], &mut [0; 41]));
    // Forking with uncommitted tokens.
    sim.cache.append(id, &[1, 2, 3], &mut [0; 3]).unwrap();
    assert!(matches!(sim.cache.fork(id), Err(EngineError::Protocol(_))));
    sim.cache.commit(id, 3).unwrap();
    // The sequence table and a sequence's block table are finite.
    let _second = sim.cache.fork(id).unwrap();
    assert!(matches!(
        sim.cache.fork(id),
        Err(EngineError::KvExhausted {
            tier: "sequence table",
            ..
        })
    ));
    // 3 tokens are unsealed, so 37 more reach the limit of 40; that makes 3 blocks of 4.
    sim.cache.append(id, &[0; 37], &mut [0; 37]).unwrap();
    sim.cache.commit(id, 37).unwrap();
    assert!(matches!(
        sim.cache.append(id, &[0; 30], &mut [0; 30]),
        Err(EngineError::KvExhausted {
            tier: "sequence block table",
            ..
        })
    ));
    sim.audit("after refused calls");
    // A handle is dead after release, and stays dead when its slot is reused.
    sim.cache.release(id).unwrap();
    protocol(sim.cache.release(id));
    protocol(sim.cache.commit(id, 0));
    let (reused, _) = sim.cache.begin_sequence(&[1, 2, 3]).unwrap();
    assert_ne!(reused, id);
    assert!(sim.cache.len(id).is_err());
    assert_eq!(sim.cache.len(reused).unwrap(), 0);
}
