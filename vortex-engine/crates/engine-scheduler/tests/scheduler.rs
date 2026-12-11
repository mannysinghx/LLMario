//! The scheduler core, stepped by hand on one thread: continuous batching, chunked prefill,
//! admission, prefix sharing, preemption, cancellation and failure.

mod rig;

use engine_core::{EngineConfig, EngineError, Watermarks};
use engine_scheduler::{Failure, FinishReason, Sampling};
use rig::kit::Rng;
use rig::{Rig, RigOpts, Shape, assert_matches_reference, drain};

const B: usize = 16;

#[test]
fn one_request_gives_the_reference_output() {
    let mut rig = Rig::new(RigOpts::default());
    let mut rng = Rng::new(1);
    for (len, max) in [(1, 5), (2, 1), (16, 9), (17, 3), (100, 30)] {
        let prompt = rng.tokens(len, rig.vocab);
        let mut stream = rig.submit(&prompt, max);
        assert_eq!(rig.sched.live(), 1);
        rig.run();
        assert_matches_reference(&rig, &mut stream, &prompt, max);
        assert!(stream.is_finished());
    }
    let stats = rig.sched.stats();
    assert_eq!((stats.submitted, stats.completed), (5, 5));
    assert_eq!(stats.generated_tokens, 5 + 1 + 9 + 3 + 30);
    assert_eq!(rig.sched.cache().usage().sequences, 0);
}

/// `max_prefill_chunk` tokens of a prompt per batch, the prompt's last token riding along with
/// the last chunk, then one token per batch.
#[test]
fn a_prompt_is_fed_in_chunks() {
    let mut rig = Rig::new(RigOpts {
        cfg: EngineConfig {
            max_prefill_chunk: 24,
            max_batch_tokens: 64,
            ..RigOpts::default().cfg
        },
        ..RigOpts::default()
    });
    let prompt = Rng::new(2).tokens(100, rig.vocab);
    let mut stream = rig.submit(&prompt, 4);
    rig.run();
    assert_matches_reference(&rig, &mut stream, &prompt, 4);
    let chunk = |n: usize, decode_rows: usize| Shape {
        prefill: vec![n],
        decode_rows,
    };
    let decode = Shape {
        prefill: vec![],
        decode_rows: 1,
    };
    // 99 prompt tokens as 24 + 24 + 24 + 24 + 3, the hundredth as a decode row of the last
    // batch, then three more tokens.
    assert_eq!(
        rig.shapes,
        [
            chunk(24, 0),
            chunk(24, 0),
            chunk(24, 0),
            chunk(24, 0),
            chunk(3, 1),
            decode.clone(),
            decode.clone(),
            decode
        ]
    );
    let stats = rig.sched.stats();
    assert_eq!((stats.prefill_tokens, stats.decode_tokens), (99, 4));
}

/// Requests that arrive while others run join the next batch; nobody waits for a batch of
/// their own.
#[test]
fn requests_share_batches() {
    let mut rig = Rig::new(RigOpts::default());
    let mut rng = Rng::new(3);
    let specs = [(40usize, 20u32), (7, 25), (130, 10), (33, 30), (90, 15)];
    let prompts: Vec<Vec<u32>> = specs
        .iter()
        .map(|&(len, _)| rng.tokens(len, rig.vocab))
        .collect();
    let mut streams = Vec::new();
    for i in 0..2 {
        streams.push(rig.submit(&prompts[i], specs[i].1));
    }
    for _ in 0..3 {
        assert!(rig.step());
    }
    for i in 2..5 {
        streams.push(rig.submit(&prompts[i], specs[i].1));
    }
    rig.run();
    for (i, stream) in streams.iter_mut().enumerate() {
        assert_matches_reference(&rig, stream, &prompts[i], specs[i].1);
    }
    // Some batch held a prefill row next to decode rows of other sequences, and some batch
    // decoded for all five at once.
    assert!(
        rig.shapes
            .iter()
            .any(|s| !s.prefill.is_empty() && s.decode_rows >= 2)
    );
    assert!(rig.shapes.iter().any(|s| s.decode_rows == 5));
    // One at a time they would need a batch per token and per chunk.
    let alone: u64 = specs
        .iter()
        .map(|&(len, max)| (len as u64 - 1).div_ceil(48).max(1) + u64::from(max) - 1)
        .sum();
    let stats = rig.sched.stats();
    assert!(
        stats.batches * 2 < alone,
        "{} batches, {alone} alone",
        stats.batches
    );
    assert_eq!(stats.completed, 5);
}

/// The batch is never larger than `max_batch_tokens` or `max_batch_rows` (checked on every
/// batch by the rig), and when rows run short every decoding sequence still gets its turn.
#[test]
fn a_small_batch_is_shared_fairly() {
    let mut rig = Rig::new(RigOpts {
        cfg: EngineConfig {
            max_batch_rows: 3,
            max_batch_tokens: 20,
            max_prefill_chunk: 12,
            ..RigOpts::default().cfg
        },
        ..RigOpts::default()
    });
    let mut rng = Rng::new(4);
    let prompts: Vec<Vec<u32>> = (0..7).map(|i| rng.tokens(5 + 9 * i, rig.vocab)).collect();
    let mut streams: Vec<_> = prompts.iter().map(|p| rig.submit(p, 12)).collect();
    rig.run();
    for (stream, prompt) in streams.iter_mut().zip(&prompts) {
        assert_matches_reference(&rig, stream, prompt, 12);
    }
    assert!(
        rig.shapes
            .iter()
            .all(|s| s.prefill.len() + s.decode_rows <= 3)
    );
}

/// Eight requests arrive together with the same system prompt. The first computes it; the
/// others wait until its blocks are sealed and reuse them.
#[test]
fn a_prompt_shared_by_requests_that_arrive_together_is_computed_once() {
    let mut rig = Rig::new(RigOpts::default());
    let mut rng = Rng::new(5);
    let system = rng.tokens(10 * B, rig.vocab);
    let prompts: Vec<Vec<u32>> = (0..8)
        .map(|i| {
            let mut p = system.clone();
            p.extend(rng.tokens(5 + 2 * i, rig.vocab));
            p
        })
        .collect();
    let mut streams: Vec<_> = prompts.iter().map(|p| rig.submit(p, 8)).collect();
    rig.run();
    for (stream, prompt) in streams.iter_mut().zip(&prompts) {
        let usage = {
            let (tokens, done) = drain(stream);
            let (want, why) = rig.reference(prompt, 8);
            assert_eq!(tokens, want);
            let (reason, usage) = done.unwrap();
            assert_eq!(reason, why);
            usage
        };
        let first = std::ptr::eq(prompt, &prompts[0]);
        assert_eq!(usage.cached_tokens as usize, if first { 0 } else { 10 * B });
    }
    let kv = rig.sched.cache().stats();
    assert_eq!(kv.prefix_hit_blocks, 7 * 10, "{kv:?}");
    assert_eq!(kv.dedup_at_seal, 0, "nothing was computed twice: {kv:?}");
    let stats = rig.sched.stats();
    assert_eq!(stats.waited_for_prefix, 7);
    assert_eq!(stats.cached_prompt_tokens, 7 * 10 * B as u64);
    // The first request's prompt less its last token, and of the others only their own text.
    let expected: usize = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| p.len() - 1 - if i == 0 { 0 } else { 10 * B })
        .sum();
    assert_eq!(stats.prefill_tokens as usize, expected);
}

/// A request that starts with what an earlier one left in the cache reuses it, whether the
/// earlier one has finished or not, and a conversation's next turn reuses the turn before.
#[test]
fn later_requests_reuse_what_is_cached() {
    let mut rig = Rig::new(RigOpts::default());
    let mut rng = Rng::new(6);
    let first = rng.tokens(5 * B + 3, rig.vocab);
    let mut a = rig.submit(&first, 20);
    rig.run();
    let (reply, _) = drain(&mut a);
    assert_eq!(reply, rig.reference(&first, 20).0);

    // The next turn: the first prompt, the reply and a new question.
    let mut second = first.clone();
    second.extend(&reply);
    second.extend(rng.tokens(9, rig.vocab));
    let mut b = rig.submit(&second, 10);
    rig.run();
    let (tokens, done) = drain(&mut b);
    assert_eq!(tokens, rig.reference(&second, 10).0);
    // 83 + 20 tokens were in the cache: 6 whole blocks of them.
    assert_eq!(done.unwrap().1.cached_tokens as usize, 6 * B);
    assert_eq!(rig.sched.stats().waited_for_prefix, 0);
}

#[test]
fn an_end_of_sequence_token_stops_a_request() {
    let prompt = Rng::new(7).tokens(30, 80);
    let free = Rig::new(RigOpts::default()).reference(&prompt, 40).0;
    // The sixth token the model produces becomes the end-of-sequence token.
    let eos = free[5];
    let cut = free.iter().position(|&t| t == eos).unwrap();
    let mut rig = Rig::new(RigOpts {
        eos: vec![79, eos],
        ..RigOpts::default()
    });
    let mut stream = rig.submit(&prompt, 40);
    rig.run();
    let (tokens, done) = drain(&mut stream);
    assert_eq!(tokens, free[..cut]);
    let (reason, usage) = done.unwrap();
    assert_eq!(reason, FinishReason::Stop);
    assert_eq!(usage.completion_tokens as usize, cut);
    assert_eq!(rig.sched.cache().usage().sequences, 0);
}

#[test]
fn a_full_context_ends_a_request() {
    let mut rig = Rig::new(RigOpts {
        cfg: EngineConfig {
            max_context: 64,
            ..RigOpts::default().cfg
        },
        ..RigOpts::default()
    });
    let mut rng = Rng::new(8);
    // 60 + 4 = 64: four tokens fit.
    let prompt = rng.tokens(60, rig.vocab);
    let mut stream = rig.submit(&prompt, 50);
    // The longest prompt that leaves room for one token.
    let longest = rng.tokens(63, rig.vocab);
    let mut one = rig.submit(&longest, 50);
    rig.run();
    let (tokens, done) = drain(&mut stream);
    assert_eq!(tokens.len(), 4);
    assert_eq!(done.unwrap().0, FinishReason::Length);
    assert_eq!(tokens, rig.reference(&prompt, 50).0);
    let (tokens, done) = drain(&mut one);
    assert_eq!(tokens.len(), 1);
    assert_eq!(done.unwrap().0, FinishReason::Length);
    assert_eq!(tokens, rig.reference(&longest, 50).0);
}

#[test]
fn requests_that_cannot_be_served_are_refused_when_submitted() {
    let mut rig = Rig::new(RigOpts {
        cfg: EngineConfig {
            max_context: 64,
            max_running: 1,
            admission_lookahead: 0,
            max_queued: 2,
            ..RigOpts::default().cfg
        },
        ..RigOpts::default()
    });
    let err = rig.submit_with(&[1; 64], 4, Sampling::GREEDY).unwrap_err();
    assert!(matches!(err, EngineError::Config(_)), "{err}");
    assert!(err.to_string().contains("64 tokens"), "{err}");
    let err = rig
        .submit_with(&[1, 80, 2], 4, Sampling::GREEDY)
        .unwrap_err();
    assert!(matches!(err, EngineError::Protocol(_)), "{err}");
    assert_eq!(rig.sched.live(), 0);

    // One running and two queued is all this configuration holds.
    let mut streams: Vec<_> = (0..3).map(|i| rig.submit(&[i + 1, 2, 3], 4)).collect();
    assert!(!rig.sched.has_room());
    let err = rig.submit_with(&[9, 9], 4, Sampling::GREEDY).unwrap_err();
    assert!(matches!(err, EngineError::KvExhausted { .. }), "{err}");
    assert!(rig.step());
    assert_eq!(rig.sched.queued(), 2);
    rig.run();
    for (i, stream) in streams.iter_mut().enumerate() {
        assert_matches_reference(&rig, stream, &[i as u32 + 1, 2, 3], 4);
    }
    assert!(rig.sched.has_room());
    assert_eq!(rig.sched.stats().submitted, 3);
}

/// A decode row carries its request's sampling settings and a draw fixed by the seed and the
/// token's position.
#[test]
fn decode_rows_carry_their_sampling_settings() {
    let mut rig = Rig::new(RigOpts::default());
    let warm = Sampling {
        temperature: 0.7,
        top_p: 0.9,
        seed: 11,
    };
    let _a = rig.submit_with(&[1, 2, 3], 6, warm).unwrap();
    let _b = rig.submit(&[4, 5], 6);
    assert!(rig.step());
    let mut draws = Vec::new();
    for _ in 0..3 {
        assert!(rig.step());
        let rows = &rig.job.sampling;
        assert_eq!(rows.len(), 2);
        let (a, b) = if rows[0].temperature == 0.7 {
            (rows[0], rows[1])
        } else {
            (rows[1], rows[0])
        };
        assert_eq!((a.temperature, a.top_p), (0.7, 0.9));
        assert_eq!((b.temperature, b.top_p), (0.0, 1.0));
        assert!((0.0..1.0).contains(&a.draw));
        draws.push(a.draw);
    }
    // A new draw at every position.
    assert!(draws[0] != draws[1] && draws[1] != draws[2], "{draws:?}");
    rig.run();

    // The same request again draws the same numbers, whatever else is in its batches.
    let mut again = Rig::new(RigOpts::default());
    let _a = again.submit_with(&[1, 2, 3], 6, warm).unwrap();
    assert!(again.step());
    for want in &draws {
        assert!(again.step());
        assert_eq!(again.job.sampling.len(), 1);
        assert_eq!(again.job.sampling[0].draw, *want);
    }
}

#[test]
fn cancelling_or_dropping_a_stream_ends_its_request() {
    let mut rig = Rig::new(RigOpts::default());
    let mut rng = Rng::new(9);
    let prompts: Vec<Vec<u32>> = (0..4).map(|_| rng.tokens(40, rig.vocab)).collect();
    let mut kept = rig.submit(&prompts[0], 40);
    let mut cancelled = rig.submit(&prompts[1], 40);
    let dropped = rig.submit(&prompts[2], 40);
    for _ in 0..6 {
        assert!(rig.step());
    }
    cancelled.cancel();
    drop(dropped);
    // A request cancelled before it was ever begun.
    let mut never = rig.submit(&prompts[3], 40);
    never.cancel();
    assert!(rig.step());
    assert_eq!(rig.sched.live(), 1);
    assert_eq!(rig.sched.cache().usage().sequences, 1);
    rig.run();

    assert_matches_reference(&rig, &mut kept, &prompts[0], 40);
    let (tokens, done) = drain(&mut cancelled);
    let (reason, usage) = done.unwrap();
    assert_eq!(reason, FinishReason::Cancelled);
    assert_eq!(usage.completion_tokens as usize, tokens.len());
    // What it produced before it was cancelled is the start of the reference's output.
    assert!(!tokens.is_empty() && tokens.len() < 40);
    assert_eq!(tokens, rig.reference(&prompts[1], 40).0[..tokens.len()]);
    let (tokens, done) = drain(&mut never);
    assert!(tokens.is_empty());
    assert_eq!(done.unwrap().0, FinishReason::Cancelled);
    let stats = rig.sched.stats();
    assert_eq!((stats.completed, stats.cancelled), (1, 3));
    assert_eq!(rig.sched.cache().usage().sequences, 0);
}

/// Four sequences that together need twice tier 0. The youngest are preempted, begun again
/// when there is room, and still produce exactly the reference's tokens.
#[test]
fn sequences_are_preempted_when_tier_0_is_full_and_resume_correctly() {
    for nvme_slots in [0, 64] {
        let mut rig = Rig::new(RigOpts {
            cfg: EngineConfig {
                max_running: 4,
                admission_lookahead: 0,
                ..RigOpts::default().cfg
            },
            tier0_slots: 20,
            nvme_slots,
            ..RigOpts::default()
        });
        let mut rng = Rng::new(10);
        let prompts: Vec<Vec<u32>> = (0..4).map(|_| rng.tokens(60, rig.vocab)).collect();
        // 60 + 100 tokens: ten blocks each.
        let mut streams: Vec<_> = prompts.iter().map(|p| rig.submit(p, 100)).collect();
        rig.run();
        for (stream, prompt) in streams.iter_mut().zip(&prompts) {
            assert_matches_reference(&rig, stream, prompt, 100);
        }
        let stats = rig.sched.stats();
        assert!(stats.preemptions >= 2, "NVMe slots {nvme_slots}: {stats:?}");
        assert_eq!(stats.completed, 4);
        assert_eq!(rig.sched.cache().usage().sequences, 0);
    }
}

#[test]
fn a_request_too_large_for_tier_0_is_failed_not_starved() {
    let mut rig = Rig::new(RigOpts {
        tier0_slots: 4,
        nvme_slots: 0,
        ..RigOpts::default()
    });
    let mut rng = Rng::new(11);
    // Seven blocks of prompt in a tier 0 of four.
    let big = rng.tokens(100, rig.vocab);
    let small = rng.tokens(20, rig.vocab);
    let mut a = rig.submit(&big, 5);
    rig.run();
    let (tokens, done) = drain(&mut a);
    assert!(tokens.is_empty());
    assert_eq!(
        done.unwrap().0,
        FinishReason::Failed(Failure::CacheTooSmall)
    );
    assert_eq!(rig.sched.cache().usage().sequences, 0);
    // The scheduler carries on.
    let mut b = rig.submit(&small, 5);
    rig.run();
    assert_matches_reference(&rig, &mut b, &small, 5);
    let stats = rig.sched.stats();
    assert_eq!((stats.failed, stats.completed), (1, 1));
}

/// Blocks that were written to NVMe are read back for a request that reuses them, and requests
/// beyond `max_running` are begun early so that this happens while others compute.
#[test]
fn blocks_on_nvme_are_restored_for_requests_begun_ahead() {
    let mut rig = Rig::new(RigOpts {
        cfg: EngineConfig {
            max_running: 2,
            admission_lookahead: 2,
            // Anything cached is written out and leaves RAM.
            watermarks: Watermarks {
                low_pct: 1,
                high_pct: 2,
                critical_pct: 95,
            },
            ..RigOpts::default().cfg
        },
        tier0_slots: 48,
        nvme_slots: 64,
        ..RigOpts::default()
    });
    let mut rng = Rng::new(12);
    let prompts: Vec<Vec<u32>> = (0..4).map(|_| rng.tokens(6 * B + 5, rig.vocab)).collect();
    let mut streams: Vec<_> = prompts.iter().map(|p| rig.submit(p, 6)).collect();
    rig.run();
    for (stream, prompt) in streams.iter_mut().zip(&prompts) {
        assert_matches_reference(&rig, stream, prompt, 6);
    }
    rig.settle();
    let usage = rig.sched.cache().usage();
    assert_eq!(usage.cached[0], 0, "cached blocks left RAM: {usage:?}");
    assert_eq!(usage.cached[2], 4 * 6);
    assert!(rig.cache_file().exists());
    let before = rig.sched.stats();
    assert_eq!(before.begun_ahead, 2);

    // The same four prompts with more to say: their blocks come back from the file.
    let mut longer: Vec<_> = prompts.iter().map(|p| rig.submit(p, 12)).collect();
    rig.run();
    for (stream, prompt) in longer.iter_mut().zip(&prompts) {
        assert_matches_reference(&rig, stream, prompt, 12);
    }
    let kv = rig.sched.cache().stats();
    assert_eq!(kv.restored, 4 * 6, "{kv:?}");
    assert_eq!(kv.io_errors, 0);
    let stats = rig.sched.stats();
    assert_eq!(stats.begun_ahead, 4);
    assert_eq!(stats.cached_prompt_tokens, 4 * 6 * B as u64);
    // Only the five tokens past the cached blocks were computed again, four of them as
    // prefill.
    assert_eq!(stats.prefill_tokens - before.prefill_tokens, 4 * 4);
}

#[test]
fn a_failed_batch_fails_its_requests_and_nothing_else() {
    let mut rig = Rig::new(RigOpts {
        cfg: EngineConfig {
            max_running: 2,
            admission_lookahead: 0,
            ..RigOpts::default().cfg
        },
        ..RigOpts::default()
    });
    let mut rng = Rng::new(13);
    let prompts: Vec<Vec<u32>> = (0..3).map(|_| rng.tokens(30, rig.vocab)).collect();
    let mut a = rig.submit(&prompts[0], 10);
    let mut b = rig.submit(&prompts[1], 10);
    // The third waits in the queue and is not part of the batch that fails.
    let mut c = rig.submit(&prompts[2], 10);
    for _ in 0..3 {
        assert!(rig.step());
    }
    rig.fail_next_batch = true;
    assert!(rig.step());
    for stream in [&mut a, &mut b] {
        let (tokens, done) = drain(stream);
        // One token came with the batch that ended the prompt, and one with each of the next
        // two.
        assert_eq!(tokens.len(), 3);
        assert_eq!(done.unwrap().0, FinishReason::Failed(Failure::Engine));
    }
    rig.run();
    assert_matches_reference(&rig, &mut c, &prompts[2], 10);
    let stats = rig.sched.stats();
    assert_eq!(
        (stats.failed, stats.completed, stats.failed_batches),
        (2, 1, 1)
    );
    assert_eq!(rig.sched.cache().usage().sequences, 0);
}

#[test]
fn build_and_complete_must_alternate() {
    let mut rig = Rig::new(RigOpts::default());
    let err = rig.sched.complete(&rig.job).unwrap_err();
    assert!(matches!(err, EngineError::Protocol(_)), "{err}");
    let mut stream = rig.submit(&[1, 2, 3], 3);
    assert!(rig.sched.build(&mut rig.job).unwrap());
    let err = rig.sched.build(&mut rig.job).unwrap_err();
    assert!(matches!(err, EngineError::Protocol(_)), "{err}");
    // A job that is not the one in flight is refused, and the batch stays in flight.
    let id = rig.job.batch.batch_id;
    rig.job.batch.batch_id = id + 7;
    assert!(rig.sched.complete(&rig.job).is_err());
    assert!(rig.sched.in_flight());
    rig.job.batch.batch_id = id;
    use engine_backend::ComputeBackend;
    rig.backend
        .execute_batch_into(&rig.job.batch, &mut rig.job.result)
        .unwrap();
    rig.sched.complete(&rig.job).unwrap();
    rig.run();
    assert_matches_reference(&rig, &mut stream, &[1, 2, 3], 3);
}

#[test]
fn shutdown_ends_every_request_and_empties_the_cache() {
    let mut rig = Rig::new(RigOpts {
        cfg: EngineConfig {
            max_running: 2,
            admission_lookahead: 1,
            ..RigOpts::default().cfg
        },
        ..RigOpts::default()
    });
    let mut rng = Rng::new(14);
    let mut streams: Vec<_> = (0..5)
        .map(|_| rig.submit(&rng.tokens(50, 80), 30))
        .collect();
    for _ in 0..4 {
        assert!(rig.step());
    }
    rig.sched.shutdown();
    assert_eq!(rig.sched.live(), 0);
    for stream in &mut streams {
        let (_, done) = drain(stream);
        assert_eq!(done.unwrap().0, FinishReason::Failed(Failure::Shutdown));
    }
    let Rig { sched, .. } = rig;
    let mut cache = sched.into_cache();
    cache.wait_io().unwrap();
    cache.clear_cached();
    cache.audit_empty().unwrap();
}

/// A seeded random mix of arrivals with shared and private prompts, cancellations and a tier 0
/// small enough to spill and preempt. The cache is audited after every batch; every stream
/// must hold the reference's output (or a start of it, if it was cancelled), and nothing may be
/// left in the cache.
#[test]
fn random_arrivals_cancellations_and_pressure() {
    let mut total = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for seed in [1u64, 2, 3] {
        let mut rig = Rig::new(RigOpts {
            cfg: EngineConfig {
                max_running: 3,
                admission_lookahead: 2,
                max_prefill_chunk: 20,
                max_batch_tokens: 40,
                max_batch_rows: 5,
                watermarks: Watermarks {
                    low_pct: 40,
                    high_pct: 60,
                    critical_pct: 90,
                },
                ..RigOpts::default().cfg
            },
            tier0_slots: 16,
            nvme_slots: 48,
            ..RigOpts::default()
        });
        let mut rng = Rng::new(seed);
        let bases: Vec<Vec<u32>> = (0..3).map(|_| rng.tokens(70, rig.vocab)).collect();
        // Every request ever made: its prompt, its limit, its stream, and whether the test
        // cancelled it. A stream holds its whole output, so all are read at the end.
        let mut live: Vec<(Vec<u32>, u32, engine_scheduler::TokenStream, bool)> = Vec::new();
        for _ in 0..400 {
            match rng.below(10) {
                // A burst of one to three requests that start with the same text.
                0 => {
                    let base = &bases[rng.below(3) as usize];
                    let shared = 20 + rng.below(50) as usize;
                    for _ in 0..1 + rng.below(3) {
                        if !rig.sched.has_room() {
                            break;
                        }
                        let mut prompt = base[..shared].to_vec();
                        let extra = rng.below(12) as usize;
                        prompt.extend(rng.tokens(extra, rig.vocab));
                        let max = 1 + rng.below(60) as u32;
                        let stream = rig.submit(&prompt, max);
                        live.push((prompt, max, stream, false));
                    }
                }
                3 if !live.is_empty() => {
                    let i = rng.below(live.len() as u64) as usize;
                    live[i].2.cancel();
                    live[i].3 = true;
                }
                _ => {
                    if !rig.step() {
                        rig.sched.poll();
                    }
                }
            }
        }
        rig.run();
        let mut cancelled = 0;
        for (prompt, max, mut stream, was_cancelled) in live {
            let (tokens, end) = drain(&mut stream);
            let (reason, _) = end.expect("every stream ends");
            let (want, why) = rig.reference(&prompt, max);
            if reason == FinishReason::Cancelled {
                assert!(was_cancelled);
                assert_eq!(tokens, want[..tokens.len()], "seed {seed}");
                cancelled += 1;
            } else {
                assert_eq!(tokens, want, "seed {seed}, a prompt of {}", prompt.len());
                assert_eq!(reason, why, "seed {seed}");
            }
        }
        let stats = rig.sched.stats();
        let kv = rig.sched.cache().stats();
        println!("seed {seed}: {stats:?}\n  {kv:?}");
        assert_eq!(stats.cancelled, cancelled);
        assert_eq!(stats.failed, 0, "seed {seed}: {stats:?}");
        assert!(stats.completed > 20, "seed {seed}: {stats:?}");
        total.0 += stats.preemptions;
        total.1 += stats.waited_for_prefix;
        total.2 += stats.cancelled;
        total.3 += kv.spilled;
        total.4 += kv.restored;
        total.5 += stats.begun_ahead;
        let Rig { sched, .. } = rig;
        let mut cache = sched.into_cache();
        cache.wait_io().unwrap();
        cache.clear_cached();
        cache
            .audit_empty()
            .unwrap_or_else(|leak| panic!("seed {seed}: leaked: {leak}"));
    }
    // The mix did go where it was meant to: preemptions, requests held back for a shared
    // prefix, cancellations, blocks written to NVMe and read back, sequences begun ahead.
    let (preemptions, waited, cancelled, spilled, restored, ahead) = total;
    assert!(
        preemptions > 0 && waited > 5 && cancelled > 5 && spilled > 20 && restored > 5 && ahead > 5,
        "{total:?}"
    );
}
