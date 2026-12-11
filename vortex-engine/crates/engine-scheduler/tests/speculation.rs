//! N-gram speculation: drafts checked as extra decode rows, accepted tokens kept, the rest
//! rolled back, and the output the same as without it.

mod rig;

use engine_core::{EngineConfig, SpeculationConfig, Watermarks};
use engine_scheduler::{FinishReason, Sampling};
use rig::kit::Rng;
use rig::{EngineRig, Rig, RigOpts, assert_matches_reference, collect, drain};

fn speculating(max_draft: u32) -> RigOpts {
    RigOpts {
        cfg: EngineConfig {
            speculation: SpeculationConfig {
                enabled: true,
                ngram: 2,
                max_draft,
                min_acceptance_pct: 50,
            },
            ..RigOpts::default().cfg
        },
        ..RigOpts::default()
    }
}

/// A stand-in model that counts round a cycle of ten: after token `t` comes `(t + 1) % 10`.
fn cycle(token: u32, _position: u32) -> u32 {
    (token + 1) % 10
}

/// As [`cycle`], except that at every seventh position it says 11 or 12, which no draft from
/// the cycle predicts.
fn cycle_with_surprises(token: u32, position: u32) -> u32 {
    if position % 7 == 3 {
        11 + position % 2
    } else {
        (token % 10 + 1) % 10
    }
}

/// What a scripted model produces for `prompt`.
fn scripted(model: fn(u32, u32) -> u32, prompt: &[u32], max: usize) -> Vec<u32> {
    let mut tokens = prompt.to_vec();
    for _ in 0..max {
        let position = tokens.len() as u32 - 1;
        tokens.push(model(tokens[position as usize], position));
    }
    tokens.split_off(prompt.len())
}

/// When the text repeats, a draft is right, and a chain of eight draft rows delivers nine
/// tokens from one batch.
#[test]
fn a_draft_that_is_right_delivers_several_tokens_per_batch() {
    let mut rig = Rig::new(speculating(8));
    rig.script = Some(cycle);
    // Two rounds of the cycle are in the prompt, so drafting can start at once.
    let prompt: Vec<u32> = (0..20).map(|i| i % 10).collect();
    let mut stream = rig.submit(&prompt, 90);
    rig.run();
    let (tokens, done) = drain(&mut stream);
    assert_eq!(tokens, scripted(cycle, &prompt, 90));
    assert_eq!(done.unwrap().0, FinishReason::Length);

    let stats = rig.sched.stats();
    // Ninety tokens at nine per batch are ten batches: the first holds the prompt as well,
    // its last token as a decode row with the first chain after it.
    assert_eq!(stats.batches, 10, "{stats:?}");
    assert_eq!(
        rig.shapes[0],
        rig::Shape {
            prefill: vec![19],
            decode_rows: 9
        }
    );
    assert_eq!(rig.longest_chain, 9);
    assert_eq!(stats.drafted_tokens, 80);
    assert_eq!(stats.accepted_draft_tokens, 80);
    assert_eq!(stats.decode_tokens, 90);
    assert_eq!(stats.speculation_pauses, 0);
    assert_eq!(rig.sched.cache().stats().rolled_back, 0);
    assert_eq!(rig.sched.cache().usage().sequences, 0);
}

/// A draft that is right only so far: the tokens up to the surprise are kept, the surprise
/// itself is the model's token, and the rows after it leave the cache.
#[test]
fn the_wrong_part_of_a_draft_is_rolled_back() {
    let mut rig = Rig::new(speculating(8));
    rig.script = Some(cycle_with_surprises);
    let prompt: Vec<u32> = (0..20).map(|i| i % 10).collect();
    let mut stream = rig.submit(&prompt, 120);
    rig.run();
    let (tokens, _) = drain(&mut stream);
    let want = scripted(cycle_with_surprises, &prompt, 120);
    assert!(want.contains(&11) && want.contains(&12));
    assert_eq!(tokens, want);

    let stats = rig.sched.stats();
    let kv = rig.sched.cache().stats();
    assert!(stats.accepted_draft_tokens > 30, "{stats:?}");
    assert!(
        stats.accepted_draft_tokens < stats.drafted_tokens,
        "{stats:?}"
    );
    // Every draft token was either accepted or rolled back.
    assert_eq!(
        kv.rolled_back,
        stats.drafted_tokens - stats.accepted_draft_tokens,
        "{stats:?} {kv:?}"
    );
    assert_eq!(
        stats.decode_tokens, 120,
        "a rejected row is not a decoded token"
    );
    assert!(stats.batches < 80, "fewer batches than tokens: {stats:?}");
}

/// The request's limits hold with drafts: `max_tokens` exactly, the context exactly, and an
/// end-of-sequence token ends the request in the middle of a chain.
#[test]
fn drafts_respect_the_requests_limits() {
    // Lengths around the chain length of nine.
    for max in [1u32, 2, 8, 9, 10, 11, 19, 31] {
        let mut rig = Rig::new(speculating(8));
        rig.script = Some(cycle);
        let prompt: Vec<u32> = (0..20).map(|i| i % 10).collect();
        let mut stream = rig.submit(&prompt, max);
        rig.run();
        let (tokens, done) = drain(&mut stream);
        assert_eq!(
            tokens,
            scripted(cycle, &prompt, max as usize),
            "max_tokens {max}"
        );
        let (reason, usage) = done.unwrap();
        assert_eq!(
            (reason, usage.completion_tokens),
            (FinishReason::Length, max)
        );
    }

    // A context of 64 with a prompt of 40: 24 tokens fit, whatever was asked for.
    let mut rig = Rig::new(RigOpts {
        cfg: EngineConfig {
            max_context: 64,
            ..speculating(8).cfg
        },
        ..speculating(8)
    });
    rig.script = Some(cycle);
    let prompt: Vec<u32> = (0..40).map(|i| i % 10).collect();
    let mut stream = rig.submit(&prompt, 200);
    rig.run();
    let (tokens, done) = drain(&mut stream);
    assert_eq!(tokens, scripted(cycle, &prompt, 24));
    assert_eq!(done.unwrap().0, FinishReason::Length);

    // Token 7 ends the sequence: the cycle from 0 stops before it, mid-chain, and the rows
    // drafted beyond it deliver nothing.
    let mut rig = Rig::new(RigOpts {
        eos: vec![7],
        ..speculating(8)
    });
    rig.script = Some(cycle);
    let prompt: Vec<u32> = [8, 9, 0, 1, 2, 3, 4, 5, 6, 8, 9, 0, 1].to_vec();
    let mut stream = rig.submit(&prompt, 50);
    rig.run();
    let (tokens, done) = drain(&mut stream);
    assert_eq!(tokens, [2, 3, 4, 5, 6]);
    assert_eq!(done.unwrap().0, FinishReason::Stop);
    assert_eq!(rig.sched.cache().usage().sequences, 0);
    rig.audit("after an end of sequence inside a chain");
}

/// A sequence whose drafts keep being wrong stops drafting for a while, then tries again.
#[test]
fn a_sequence_that_drafts_badly_pauses() {
    /// Looks like a cycle for two tokens, then never repeats: every draft is wrong after its
    /// first token or sooner.
    fn misleading(token: u32, position: u32) -> u32 {
        match position % 3 {
            0 => 1,
            1 => 2,
            _ => 20 + (position / 3) % 50 + token % 2,
        }
    }
    let mut rig = Rig::new(speculating(8));
    rig.script = Some(misleading);
    let prompt: Vec<u32> = vec![1, 2, 60, 1, 2, 61, 1, 2];
    let mut stream = rig.submit(&prompt, 200);
    rig.run();
    let (tokens, _) = drain(&mut stream);
    assert_eq!(tokens, scripted(misleading, &prompt, 200));
    let stats = rig.sched.stats();
    assert!(stats.speculation_pauses >= 2, "{stats:?}");
    // Without the pauses every third batch would carry a rejected draft; with them most of the
    // output is decoded without one.
    assert!(stats.drafted_tokens < 200, "{stats:?}");
    assert!(
        stats.accepted_draft_tokens * 2 < stats.drafted_tokens,
        "{stats:?}"
    );
}

/// With the real model: whatever is drafted, accepted or rejected, every request's output is
/// what it is without speculation, greedy or sampled, alone or sharing batches and blocks.
#[test]
fn output_is_the_same_with_speculation_on_or_off() {
    let mut rng = Rng::new(50);
    // Prompts that repeat themselves, so that drafts are made; whether the model then agrees is
    // up to the model.
    let prompts: Vec<Vec<u32>> = (0..6)
        .map(|i| {
            let phrase = rng.tokens(4 + i, 80);
            let mut prompt = Vec::new();
            while prompt.len() < 30 + 9 * i {
                prompt.extend(&phrase);
            }
            prompt
        })
        .collect();
    let mut rig = Rig::new(RigOpts {
        cfg: EngineConfig {
            max_batch_rows: 12,
            max_running: 4,
            watermarks: Watermarks {
                low_pct: 40,
                high_pct: 60,
                critical_pct: 90,
            },
            ..speculating(6).cfg
        },
        tier0_slots: 40,
        ..speculating(6)
    });
    let mut streams: Vec<_> = prompts.iter().map(|p| rig.submit(p, 60)).collect();
    rig.run();
    for (stream, prompt) in streams.iter_mut().zip(&prompts) {
        // The reference knows nothing of speculation: one token per batch.
        assert_matches_reference(&rig, stream, prompt, 60);
    }
    let stats = rig.sched.stats();
    let kv = rig.sched.cache().stats();
    println!("{stats:?}\n{kv:?}");
    assert!(stats.drafted_tokens > 50, "{stats:?}");
    assert_eq!(
        kv.rolled_back,
        stats.drafted_tokens - stats.accepted_draft_tokens
    );
    assert!(kv.rolled_back > 20, "{kv:?}");
    assert_eq!(stats.completed, 6);
    let Rig { sched, .. } = rig;
    let mut cache = sched.into_cache();
    cache.wait_io().unwrap();
    cache.clear_cached();
    cache.audit_empty().unwrap();
}

/// The same through the engine's threads, with sampled requests: the draw of a row depends on
/// its position only, so a drafted row is judged against the token sampling would have chosen.
#[test]
fn sampled_requests_are_unchanged_by_speculation_in_the_engine() {
    let rig = EngineRig::new(speculating(6));
    let mut rng = Rng::new(51);
    let cases: Vec<(Vec<u32>, Sampling)> = (0..6u64)
        .map(|i| {
            let phrase = rng.tokens(5, rig.vocab);
            let prompt: Vec<u32> = phrase.iter().cycle().take(40).copied().collect();
            let sampling = if i % 3 == 0 {
                Sampling::GREEDY
            } else {
                Sampling {
                    temperature: 0.7,
                    top_p: 0.9,
                    seed: i,
                }
            };
            (prompt, sampling)
        })
        .collect();
    let mut streams: Vec<_> = cases
        .iter()
        .map(|(prompt, sampling)| rig.submit(prompt, 50, *sampling))
        .collect();
    for (stream, (prompt, sampling)) in streams.iter_mut().zip(&cases) {
        let (tokens, _, _) = collect(stream);
        assert_eq!(tokens, rig.reference(prompt, 50, *sampling).0);
    }
    let metrics = rig.engine.metrics();
    assert!(
        metrics.scheduler.drafted_tokens > 30,
        "{:?}",
        metrics.scheduler
    );
    let report = rig.engine.shutdown().unwrap();
    assert!(report.is_clean(), "{report:?}");
}

/// Speculation is off unless asked for.
#[test]
fn nothing_is_drafted_by_default() {
    assert!(!EngineConfig::default().speculation.enabled);
    let mut rig = Rig::new(RigOpts::default());
    rig.script = Some(cycle);
    let prompt: Vec<u32> = (0..20).map(|i| i % 10).collect();
    let mut stream = rig.submit(&prompt, 30);
    rig.run();
    assert_eq!(drain(&mut stream).0, scripted(cycle, &prompt, 30));
    let stats = rig.sched.stats();
    assert_eq!((stats.drafted_tokens, stats.batches), (0, 30));
    assert_eq!(rig.longest_chain, 1);
}
