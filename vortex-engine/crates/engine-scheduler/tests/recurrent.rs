//! A model with recurrent state (the tiny Qwen4) through the scheduler: each running sequence
//! holds a state slot of its own, sequences that share a prompt each compute it in full, a
//! preempted sequence computes its state again, and speculation stays off. Whatever the
//! batches look like, every request must give exactly what the model gives it alone.
//!
//! The stepped [`Rig`] takes the backend's greedy tokens and does not sample, so requests
//! there are greedy; sampled ones run through the engine ([`EngineRig`]), which samples.

mod rig;

use engine_core::{EngineConfig, EngineError, SpeculationConfig};
use engine_scheduler::{FinishReason, Sampling};
use rig::kit::Rng;
use rig::kit::qwen4::TOP_K;
use rig::{EngineRig, Rig, RigOpts, Which, collect, drain, reference};

const B: usize = 16;

fn qwen4(which: Which, cfg: EngineConfig) -> RigOpts {
    RigOpts {
        backend: which,
        cfg: EngineConfig {
            max_context: TOP_K,
            ..cfg
        },
        qwen4: true,
        ..RigOpts::default()
    }
}

/// A test of each scenario on the CPU backend, and on Metal (stage 7): the reference runs on
/// the same backend, so whatever the scheduler does must give exactly its tokens there too.
macro_rules! on_each_backend {
    ($($name:ident),* $(,)?) => {
        $(
            mod $name {
                use super::*;

                #[test]
                fn cpu() {
                    super::$name(Which::Cpu);
                }

                #[cfg(target_os = "macos")]
                #[test]
                fn metal() {
                    super::$name(Which::Metal);
                }
            }
        )*
    };
}

on_each_backend!(
    sequences_take_turns_with_the_state_slots,
    a_shared_prompt_is_computed_by_each_request,
    a_preempted_sequence_computes_its_state_again,
    past_the_budget_a_preempted_sequence_chooses_as_before,
    cancelling_gives_the_state_slot_back,
    speculation_is_off_for_a_recurrent_model,
    sampled_and_greedy_requests_through_the_engine,
    one_request_alone,
);

fn base() -> EngineConfig {
    EngineConfig {
        max_running: 3,
        admission_lookahead: 1,
        max_prefill_chunk: 20,
        max_batch_tokens: 48,
        max_batch_rows: 8,
        ..RigOpts::default().cfg
    }
}

fn warm(seed: u64) -> Sampling {
    Sampling {
        temperature: 0.8,
        top_p: 0.9,
        seed,
    }
}

/// Runs every stream's request to its end and checks it against the model alone.
fn check(rig: &mut Rig, jobs: &[(Vec<u32>, u32, Sampling)]) {
    let mut streams: Vec<_> = jobs
        .iter()
        .map(|(p, max, s)| rig.submit_with(p, *max, *s).expect("accepted"))
        .collect();
    let mut most = 0;
    while rig.step() {
        most = most.max(rig.sched.stats().state_slots_used);
        assert!(rig.sched.stats().state_slots_used <= rig.opts.cfg.max_running);
    }
    assert!(
        most >= 2,
        "sequences ran side by side: at most {most} at once"
    );
    for (stream, (prompt, max, sampling)) in streams.iter_mut().zip(jobs) {
        let (tokens, done) = drain(stream);
        let (want, why) = reference(&rig.weights, &rig.opts, prompt, *max, *sampling);
        assert_eq!(
            tokens,
            want,
            "a prompt of {} tokens: the scheduler's output is not the model's",
            prompt.len()
        );
        let (reason, usage) = done.expect("the stream has ended");
        assert_eq!(reason, why);
        assert_eq!(usage.cached_tokens, 0, "nothing comes from the cache");
    }
    assert_eq!(
        rig.sched.stats().state_slots_used,
        0,
        "every slot came back"
    );
    assert_eq!(rig.sched.cache().usage().sequences, 0);
}

/// More requests than state slots, in chunks and mixed batches: each slot is used by several
/// sequences in turn, and a new sequence never sees an old one's state.
fn sequences_take_turns_with_the_state_slots(which: Which) {
    let mut rig = Rig::new(qwen4(which, base()));
    let mut rng = Rng::new(61);
    let jobs: Vec<_> = (0..7)
        .map(|i| {
            let prompt = rng.tokens(1 + 13 * i, rig.vocab);
            (prompt, 12 + 3 * i as u32, Sampling::GREEDY)
        })
        .collect();
    check(&mut rig, &jobs);
    let stats = rig.sched.stats();
    assert_eq!(stats.state_slots, 3);
    assert_eq!(stats.completed, 7);
    assert!(stats.prefix_sharing_off);
    assert!(!stats.speculation_off, "speculation was not asked for");
}

/// Requests that share a long prompt each compute all of it: a recurrent state cannot start
/// from another sequence's cached blocks. Nobody waits for anybody.
fn a_shared_prompt_is_computed_by_each_request(which: Which) {
    let mut rig = Rig::new(qwen4(which, base()));
    let mut rng = Rng::new(62);
    let system = rng.tokens(4 * B, rig.vocab);
    let jobs: Vec<_> = (0..4)
        .map(|i| {
            let mut prompt = system.clone();
            prompt.extend(rng.tokens(3 + i, rig.vocab));
            (prompt, 10, Sampling::GREEDY)
        })
        .collect();
    check(&mut rig, &jobs);
    // A later turn of the first conversation, after everything is cached.
    let mut turn = jobs[0].0.clone();
    turn.extend(rng.tokens(5, rig.vocab));
    check(
        &mut rig,
        &[
            (turn.clone(), 8, Sampling::GREEDY),
            (turn, 8, Sampling::GREEDY),
        ],
    );
    let stats = rig.sched.stats();
    assert_eq!(stats.cached_prompt_tokens, 0);
    assert_eq!(stats.waited_for_prefix, 0);
    assert_eq!(rig.sched.cache().stats().prefix_hit_blocks, 0);
    let prompts: usize =
        jobs.iter().map(|(p, _, _)| p.len() - 1).sum::<usize>() + 2 * (jobs[0].0.len() + 5 - 1);
    assert_eq!(
        stats.prefill_tokens as usize, prompts,
        "every prompt in full"
    );
}

/// Sequences preempted for want of tier 0 give their state slot back and, begun again,
/// compute their state from the start.
fn a_preempted_sequence_computes_its_state_again(which: Which) {
    let mut rig = Rig::new(RigOpts {
        tier0_slots: 12,
        nvme_slots: 0,
        ..qwen4(
            which,
            EngineConfig {
                max_running: 3,
                admission_lookahead: 0,
                ..base()
            },
        )
    });
    let mut rng = Rng::new(63);
    // 40 + 50 tokens: six blocks each, three of them in a tier 0 of twelve.
    let jobs: Vec<_> = (0..3)
        .map(|_| (rng.tokens(40, rig.vocab), 50, Sampling::GREEDY))
        .collect();
    check(&mut rig, &jobs);
    let stats = rig.sched.stats();
    assert!(stats.preemptions >= 1, "{stats:?}");
    assert_eq!(stats.completed, 3);
}

/// The same past the indexer's budget (stage 6): with the tiny Qwen4 whose attention is sparse
/// from position 19 on, a preempted sequence begun again rebuilds its pooled keys and chooses
/// as the model alone does.
fn past_the_budget_a_preempted_sequence_chooses_as_before(which: Which) {
    let mut rig = Rig::new(RigOpts {
        tier0_slots: 12,
        nvme_slots: 0,
        sparse: true,
        ..qwen4(
            which,
            EngineConfig {
                max_running: 3,
                admission_lookahead: 0,
                ..base()
            },
        )
    });
    let mut rng = Rng::new(64);
    let jobs: Vec<_> = (0..3)
        .map(|_| (rng.tokens(40, rig.vocab), 50, Sampling::GREEDY))
        .collect();
    check(&mut rig, &jobs);
    let stats = rig.sched.stats();
    assert!(stats.preemptions >= 1, "{stats:?}");
    assert_eq!(stats.completed, 3);
}

/// A cancelled request gives its state slot back, and the slot's next sequence and the
/// request beside it are unchanged.
fn cancelling_gives_the_state_slot_back(which: Which) {
    let mut rig = Rig::new(qwen4(
        which,
        EngineConfig {
            max_running: 2,
            admission_lookahead: 0,
            ..base()
        },
    ));
    let mut rng = Rng::new(67);
    let prompts: Vec<Vec<u32>> = (0..3).map(|_| rng.tokens(30, rig.vocab)).collect();
    let mut kept = rig.submit(&prompts[0], 40);
    let mut cancelled = rig.submit(&prompts[1], 40);
    for _ in 0..6 {
        assert!(rig.step());
    }
    assert_eq!(rig.sched.stats().state_slots_used, 2);
    cancelled.cancel();
    // Takes the slot the cancelled one gives back.
    let mut next = rig.submit(&prompts[2], 30);
    rig.run();
    let (tokens, done) = drain(&mut cancelled);
    assert_eq!(done.unwrap().0, FinishReason::Cancelled);
    assert!(!tokens.is_empty() && tokens.len() < 40);
    assert_eq!(tokens, rig.reference(&prompts[1], 40).0[..tokens.len()]);
    for (stream, prompt, max) in [(&mut kept, &prompts[0], 40), (&mut next, &prompts[2], 30)] {
        assert_eq!(drain(stream).0, rig.reference(prompt, max).0);
    }
    let stats = rig.sched.stats();
    assert_eq!((stats.completed, stats.cancelled), (2, 1));
    assert_eq!(stats.state_slots_used, 0);
}

/// Speculation asked for is switched off, and says so; output is the model's.
fn speculation_is_off_for_a_recurrent_model(which: Which) {
    let mut rig = Rig::new(qwen4(
        which,
        EngineConfig {
            speculation: SpeculationConfig {
                enabled: true,
                ngram: 2,
                max_draft: 4,
                min_acceptance_pct: 50,
            },
            ..base()
        },
    ));
    let mut rng = Rng::new(64);
    // Text that repeats, which would be drafted.
    let phrase = rng.tokens(4, rig.vocab);
    let jobs: Vec<_> = (0..3)
        .map(|i| {
            let prompt: Vec<u32> = phrase.iter().copied().cycle().take(30 + i).collect();
            (prompt, 20, Sampling::GREEDY)
        })
        .collect();
    check(&mut rig, &jobs);
    let stats = rig.sched.stats();
    assert!(stats.speculation_off);
    assert_eq!(stats.drafted_tokens, 0);
    assert!(rig.longest_chain <= 1, "no sequence had two decode rows");
}

#[test]
fn fewer_state_slots_than_running_sequences_are_refused() {
    let opts = qwen4(Which::Cpu, base());
    let parts = rig::parts(&RigOpts {
        qwen4: false,
        ..opts.clone()
    });
    let err = parts.sched.with_state_slots(2).err().expect("refused");
    assert!(
        matches!(&err, EngineError::Config(m) if m.contains("each needs one")),
        "{err}"
    );
    // None at all: a model without recurrent state, nothing changes.
    let parts = rig::parts(&RigOpts {
        qwen4: false,
        ..opts
    });
    let stats = parts.sched.with_state_slots(0).unwrap().stats();
    assert_eq!(stats.state_slots, 0);
    assert!(!stats.prefix_sharing_off && !stats.speculation_off);
}

/// Greedy and sampled requests from several threads through the engine, which samples: each
/// gives what the model gives it alone with the same seed.
fn sampled_and_greedy_requests_through_the_engine(which: Which) {
    let rig = EngineRig::new(qwen4(which, base()));
    let mut rng = Rng::new(66);
    let jobs: Vec<_> = (0..8)
        .map(|i| {
            let sampling = if i % 2 == 0 {
                Sampling::GREEDY
            } else {
                warm(i as u64)
            };
            (
                rng.tokens(5 + 11 * i, rig.vocab),
                20 + 2 * i as u32,
                sampling,
            )
        })
        .collect();
    std::thread::scope(|s| {
        for (prompt, max, sampling) in &jobs {
            let rig = &rig;
            s.spawn(move || {
                let (tokens, reason, usage) = collect(&mut rig.submit(prompt, *max, *sampling));
                let (want, why) = rig.reference(prompt, *max, *sampling);
                assert_eq!(tokens, want, "a prompt of {} tokens", prompt.len());
                assert_eq!((reason, usage.cached_tokens), (why, 0));
            });
        }
    });
    let m = rig.engine.metrics();
    assert_eq!(m.scheduler.completed, 8);
    assert_eq!(
        (m.scheduler.state_slots, m.scheduler.state_slots_used),
        (3, 0)
    );
}

/// What one request gives alone through the scheduler is what the model gives.
fn one_request_alone(which: Which) {
    let mut rig = Rig::new(qwen4(which, base()));
    let prompt = Rng::new(65).tokens(37, rig.vocab);
    let mut stream = rig.submit(&prompt, 30);
    rig.run();
    let (tokens, done) = drain(&mut stream);
    assert_eq!(tokens, rig.reference(&prompt, 30).0);
    assert_eq!(done.unwrap().0, FinishReason::Length);
}
