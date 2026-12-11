//! `KvCache::rollback`: taking back tokens that were appended but will not be committed.
//!
//! Speculative decoding appends a draft, commits the part the model confirmed and rolls the
//! rest back (`CLAUDE.md` §7, Phase 4: "clean tail-token rollback"). Clean means: the sequence
//! is exactly as if the rejected tokens had never been appended, its blocks hash and share as
//! before, and no slot stays behind.

mod common;

use common::{Rng, Sim, SimOpts, spill_everything};
use engine_core::EngineError;
use engine_kv::{KvStats, SeqStatus};

const B: usize = 16;

fn table(sim: &Sim, i: usize) -> Vec<u32> {
    sim.cache.block_table(sim.seqs[i].id).unwrap().to_vec()
}

#[test]
fn a_rejected_draft_leaves_nothing_behind() {
    let mut rng = Rng::new(41);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 32,
        ..SimOpts::default()
    });
    // One full block and 10 tokens of a second.
    let a = sim.run(&rng.tokens(B + 10));
    let before = (sim.cache.usage(), table(&sim, a));
    let id = sim.seqs[a].id;

    // Nothing uncommitted: nothing to take back.
    assert_eq!(sim.rollback(a).unwrap(), 0);
    assert_eq!(sim.cache.stats().rolled_back, 0);

    // A draft of 30 tokens: the rest of block 1, all of block 2 and part of block 3.
    sim.append(a, &rng.tokens(30)).unwrap();
    assert_eq!(sim.cache.len(id).unwrap(), (B + 40) as u64);
    assert_eq!(sim.cache.committed_len(id).unwrap(), (B + 10) as u64);
    assert_eq!(sim.cache.usage().tier0_used, before.0.tier0_used + 2);
    sim.audit("with a draft appended");

    // All of it is rejected.
    assert_eq!(sim.rollback(a).unwrap(), 30);
    assert_eq!(sim.cache.len(id).unwrap(), (B + 10) as u64);
    assert_eq!(sim.cache.usage(), before.0);
    assert_eq!(table(&sim, a), before.1);
    assert_eq!(sim.cache.stats().rolled_back, 30);
    sim.audit("after the rollback");
    sim.verify_all();

    // The sequence carries on as if the draft had never been there: the tokens that really
    // come next seal block 1, and a second sequence with the same text finds it.
    let truth = rng.tokens(B);
    sim.feed(a, &truth).unwrap();
    sim.verify_all();
    let mut prompt = sim.seqs[a].tokens.clone();
    prompt.push(7);
    let b = sim.begin(&prompt).unwrap();
    assert_eq!(sim.seqs[b].matched, 2 * B);
    assert_eq!(table(&sim, a)[..2], table(&sim, b)[..2]);

    sim.release_all();
    sim.cache.clear_cached();
    sim.cache.audit_empty().unwrap();
}

#[test]
fn the_accepted_part_of_a_draft_is_kept_and_sealed() {
    let mut rng = Rng::new(42);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 32,
        ..SimOpts::default()
    });
    let a = sim.run(&rng.tokens(B + 10));
    let id = sim.seqs[a].id;
    let sealed_before = sim.cache.stats().blocks_sealed;

    // 30 tokens drafted, the first 8 confirmed: that fills block 1 (10 + 8 = 16 + 2), which is
    // sealed although the draft went on past it.
    sim.append(a, &rng.tokens(30)).unwrap();
    sim.commit(a, 8).unwrap();
    assert_eq!(sim.cache.stats().blocks_sealed, sealed_before + 1);
    assert_eq!(sim.rollback(a).unwrap(), 22);
    assert_eq!(sim.cache.len(id).unwrap(), (2 * B + 2) as u64);
    // Blocks 0 and 1 sealed, block 2 holds the two confirmed tokens; block 3 is gone.
    assert_eq!(sim.cache.blocks(id).unwrap().len(), 3);
    assert_eq!(table(&sim, a).len(), 3);
    assert_eq!(sim.cache.status(id).unwrap(), SeqStatus::Ready);
    sim.audit("after a partly accepted draft");
    sim.verify_all();

    // A draft that is confirmed whole needs no rollback, and one that ends on a block boundary
    // frees no block.
    sim.append(a, &rng.tokens(14)).unwrap();
    sim.commit(a, 14).unwrap();
    assert_eq!(sim.rollback(a).unwrap(), 0);
    let blocks = sim.cache.usage().blocks;
    sim.append(a, &rng.tokens(5)).unwrap();
    assert_eq!(sim.cache.usage().blocks, blocks + 1);
    assert_eq!(sim.rollback(a).unwrap(), 5);
    assert_eq!(sim.cache.usage().blocks, blocks);
    sim.audit("after a draft that started a block");
    sim.verify_all();

    sim.release_all();
    sim.cache.clear_cached();
    sim.cache.audit_empty().unwrap();
}

/// A draft appended to a tail that a fork shares copies the tail first. Rolling the draft back
/// keeps the copy (it holds the committed tokens) and never touches the fork's data.
#[test]
fn a_draft_on_a_shared_tail_does_not_disturb_the_fork() {
    let mut rng = Rng::new(43);
    let mut sim = Sim::new(SimOpts {
        t0_slots: 32,
        ..SimOpts::default()
    });
    let a = sim.run(&rng.tokens(2 * B + 5));
    let f = sim.fork(a).unwrap();
    let shared_tail = table(&sim, f)[2];

    sim.append(a, &rng.tokens(3 * B)).unwrap();
    assert_eq!(sim.cache.stats().cow_copies, 1);
    assert_ne!(table(&sim, a)[2], shared_tail);
    assert_eq!(sim.rollback(a).unwrap(), 3 * B);
    assert_eq!(table(&sim, f)[2], shared_tail);
    assert_eq!(table(&sim, a).len(), 3);
    sim.audit("after the rollback");
    sim.verify_all();

    // Both go on writing their own tokens.
    sim.feed(a, &rng.tokens(B)).unwrap();
    sim.feed(f, &rng.tokens(B)).unwrap();
    sim.verify_all();
    // A fork of a sequence with a draft pending is still refused.
    sim.append(a, &[1, 2, 3]).unwrap();
    let err = sim.fork(a).unwrap_err();
    assert!(matches!(err, EngineError::Protocol(_)), "{err}");
    sim.rollback(a).unwrap();
    sim.fork(a).unwrap();

    sim.release_all();
    sim.cache.clear_cached();
    sim.cache.audit_empty().unwrap();
}

#[test]
fn a_stale_handle_is_refused() {
    let mut sim = Sim::new(SimOpts::default());
    let a = sim.run(&[1, 2, 3]);
    let id = sim.seqs[a].id;
    sim.release(a);
    let err = sim.cache.rollback(id).unwrap_err();
    assert!(matches!(err, EngineError::Protocol(_)), "{err}");
}

fn exhausted(result: Result<(), EngineError>, context: &str) -> bool {
    match result {
        Ok(()) => false,
        Err(EngineError::KvExhausted { .. }) => true,
        Err(other) => panic!("{context}: {other}"),
    }
}

/// A seeded random mix of prefill, drafts that are confirmed in part and rolled back, forks,
/// releases and maintenance, on tiers small enough that blocks are spilled and read back. The
/// full audit runs after every operation, and at the end the cache must be empty.
fn stress(opts: SimOpts, seed: u64, steps: usize) -> (u64, KvStats) {
    let b = opts.block_tokens as usize;
    let max_blocks = opts.max_blocks_per_seq as usize;
    let mut sim = Sim::new(opts);
    let mut rng = Rng::new(seed);
    let prompts: Vec<Vec<u32>> = (0..3)
        .map(|_| {
            let len = (2 + rng.below(4)) * b + rng.below(b);
            rng.tokens(len)
        })
        .collect();
    let mut drafts = 0u64;

    for step in 0..steps {
        let context = format!("seed {seed}, step {step}");
        sim.cache.advance_tick();
        let live = sim.seqs.len();
        match rng.below(100) {
            0..=14 => {
                let base = &prompts[rng.below(prompts.len())];
                let prompt = base[..1 + rng.below(base.len())].to_vec();
                match sim.begin(&prompt) {
                    Ok(_) | Err(EngineError::KvExhausted { .. }) => {}
                    Err(other) => panic!("{context}: begin: {other}"),
                }
            }
            15..=69 if live > 0 => {
                let i = rng.below(live);
                if !sim.ready(i) {
                    sim.cache.wait_io().unwrap();
                    assert!(sim.ready(i), "{context}: a restore did not complete");
                }
                if sim.seqs[i].tokens.len() / b + 5 > max_blocks {
                    sim.release(i);
                } else if !sim.seqs[i].todo.is_empty() {
                    let n = (1 + rng.below(3 * b)).min(sim.seqs[i].todo.len());
                    let tokens: Vec<u32> = sim.seqs[i].todo.drain(..n).collect();
                    if exhausted(sim.feed(i, &tokens), &context) {
                        sim.release(i);
                    }
                } else {
                    // A draft of 1 to 40 tokens, of which a random part is confirmed.
                    let drafted = 1 + rng.below(40);
                    let draft = rng.tokens(drafted);
                    if exhausted(sim.append(i, &draft), &context) {
                        sim.cache.maintain().unwrap();
                        sim.cache.wait_io().unwrap();
                    } else {
                        let accepted = rng.below(drafted + 1);
                        sim.commit(i, accepted).unwrap();
                        sim.audit(&context);
                        assert_eq!(sim.rollback(i).unwrap(), drafted - accepted, "{context}");
                        drafts += 1;
                    }
                }
            }
            70..=77 if live > 0 => {
                let i = rng.below(live);
                match sim.fork(i) {
                    Ok(_) | Err(EngineError::KvExhausted { .. }) => {}
                    Err(other) => panic!("{context}: fork: {other}"),
                }
            }
            78..=88 if live > 0 => sim.release(rng.below(live)),
            89..=95 => {
                sim.cache.maintain().unwrap();
            }
            _ => sim.verify_all(),
        }
        sim.audit(&context);
    }

    sim.verify_all();
    sim.release_all();
    sim.cache.wait_io().unwrap();
    sim.cache.clear_cached();
    sim.cache
        .audit_empty()
        .unwrap_or_else(|leak| panic!("seed {seed}: leaked: {leak}"));
    (drafts, sim.cache.stats())
}

#[test]
fn drafts_and_rollbacks_leak_no_block() {
    let mut drafts = 0;
    let (mut rolled_back, mut spilled, mut restored, mut cow) = (0, 0, 0, 0);
    for seed in [1, 2, 3, 0xD4AF7] {
        // Unified memory with an NVMe tier, then device-like memory with a host tier between.
        for unified in [true, false] {
            let (d, stats) = stress(
                SimOpts {
                    t0_slots: 40,
                    unified,
                    tier1_slots: if unified { 0 } else { 12 },
                    nvme_slots: 64,
                    max_sequences: 6,
                    max_blocks_per_seq: 24,
                    max_unsealed_tokens: 64,
                    watermarks: spill_everything(),
                    ..SimOpts::default()
                },
                seed,
                2000,
            );
            drafts += d;
            rolled_back += stats.rolled_back;
            spilled += stats.spilled;
            restored += stats.restored;
            cow += stats.cow_copies;
            assert_eq!(stats.io_errors, 0);
        }
    }
    assert!(drafts > 1000, "{drafts} drafts");
    assert!(rolled_back > 10_000, "{rolled_back} tokens rolled back");
    // The mix did reach the NVMe tier and drafts on shared tails.
    assert!(
        spilled > 100 && restored > 20,
        "{spilled} spilled, {restored} restored"
    );
    assert!(cow > 20, "{cow} tail copies");
}
