//! The CPU backend computing into the real paged cache of `engine-kv`: shared prefixes, forks
//! with copy-on-write, and blocks that go to the NVMe tier and come back in the middle of a
//! conversation. Every answer is compared, bit for bit, with a fresh backend that never saw a
//! cache.

mod common;

use common::*;
use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::{BackendOptions, ComputeBackend, HostKvStore, KvDtype, ModelWeights};
use engine_core::{ModelArch, Watermarks};
use engine_weights::Dtype;
use std::sync::Arc;

const B: u32 = 16;

fn options() -> BackendOptions {
    BackendOptions {
        block_tokens: B,
        kv_dtype: KvDtype::F16,
        max_batch_tokens: 128,
        max_batch_rows: 8,
        max_context: 192,
        state_slots: 0,
    }
}

fn backend(weights: &Arc<ModelWeights>, slots: u32) -> CpuBackend {
    let mut be = CpuBackend::with_simd(weights.clone(), options(), SimdLevel::Scalar).unwrap();
    let block_bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(slots as usize, block_bytes).unwrap();
    be
}

fn rig(be: &CpuBackend, opts: &RigOpts) -> CacheRig<HostKvStore> {
    let store = be.kv_store().expect("the pool exists");
    CacheRig::new(store, be.kv_layout().block_bytes(), KvDtype::F16, opts)
}

/// What a backend with no cache history computes for `tokens`.
fn reference(weights: &Arc<ModelWeights>, tokens: &[u32]) -> Vec<f32> {
    fresh_logits(&mut backend(weights, 32), B, 32, tokens)
}

fn model() -> (TinyModel, Arc<ModelWeights>) {
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0));
    let weights = Arc::new(model.open());
    (model, weights)
}

#[test]
fn a_shared_prompt_is_computed_once_and_answers_stay_exact() {
    let (model, weights) = model();
    let mut be = backend(&weights, 32);
    let mut rig = rig(
        &be,
        &RigOpts {
            nvme_slots: 0,
            ..RigOpts::default()
        },
    );
    let mut rng = Rng::new(40);
    let system = rng.tokens(48, model.spec.vocab);
    let mut prompts = Vec::new();
    for i in 0..4 {
        let mut p = system.clone();
        p.extend(rng.tokens(5 + 3 * i, model.spec.vocab));
        prompts.push(p);
    }

    let mut seqs = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        let (seq, matched) = rig.begin(prompt);
        // The first request computes everything; the others find the three system blocks.
        assert_eq!(matched, if i == 0 { 0 } else { 48 }, "request {i}");
        rig.feed_prompt(&mut be, seq, prompt, matched, 20);
        assert_eq!(
            be.logits(0).unwrap(),
            &reference(&weights, prompt)[..],
            "request {i}"
        );
        seqs.push(seq);
    }
    let stats = rig.cache.stats();
    assert_eq!(stats.prefix_hit_blocks, 9);
    // All four share the same three tier-0 slots for the system prompt.
    for seq in &seqs[1..] {
        assert_eq!(
            rig.cache.block_table(*seq).unwrap()[..3],
            rig.cache.block_table(seqs[0]).unwrap()[..3]
        );
    }

    // The four continue together in one batch, each with its own next token.
    let next: Vec<[u32; 1]> = (0..4).map(|i| [(i * 9 + 1) % model.spec.vocab]).collect();
    let rows: Vec<RigRow<'_>> = seqs
        .iter()
        .zip(&next)
        .map(|(&seq, tokens)| RigRow {
            seq,
            tokens,
            decode: true,
        })
        .collect();
    rig.step(&mut be, &rows).unwrap();
    for (i, prompt) in prompts.iter().enumerate() {
        let mut all = prompt.clone();
        all.push(next[i][0]);
        assert_eq!(
            be.logits(i).unwrap(),
            &reference(&weights, &all)[..],
            "request {i}"
        );
    }
    for seq in seqs {
        rig.cache.release(seq).unwrap();
    }
    rig.cache.audit().unwrap();
}

#[test]
fn a_fork_copies_its_tail_and_both_branches_stay_exact() {
    let (model, weights) = model();
    let mut be = backend(&weights, 32);
    let mut rig = rig(
        &be,
        &RigOpts {
            nvme_slots: 0,
            ..RigOpts::default()
        },
    );
    let prompt = Rng::new(41).tokens(40, model.spec.vocab);
    let (a, matched) = rig.begin(&prompt);
    rig.feed_prompt(&mut be, a, &prompt, matched, 64);
    let b = rig.cache.fork(a).unwrap();
    assert_eq!(
        rig.cache.block_table(a).unwrap(),
        rig.cache.block_table(b).unwrap()
    );

    let (mut ta, mut tb) = (prompt.clone(), prompt.clone());
    for step in 0..10u32 {
        let (xa, xb) = (
            [step % model.spec.vocab],
            [(step * 5 + 2) % model.spec.vocab],
        );
        rig.step(
            &mut be,
            &[
                RigRow {
                    seq: a,
                    tokens: &xa,
                    decode: true,
                },
                RigRow {
                    seq: b,
                    tokens: &xb,
                    decode: true,
                },
            ],
        )
        .unwrap();
        ta.push(xa[0]);
        tb.push(xb[0]);
        assert_eq!(
            be.logits(0).unwrap(),
            &reference(&weights, &ta)[..],
            "branch a, step {step}"
        );
        assert_eq!(
            be.logits(1).unwrap(),
            &reference(&weights, &tb)[..],
            "branch b, step {step}"
        );
    }
    // One copy: the first branch to append took a private tail, the other kept the original.
    assert_eq!(rig.cache.stats().cow_copies, 1);
    let (table_a, table_b) = (
        rig.cache.block_table(a).unwrap(),
        rig.cache.block_table(b).unwrap(),
    );
    assert_eq!(table_a[..2], table_b[..2]);
    assert_ne!(table_a[2], table_b[2]);
    rig.cache.audit().unwrap();
}

/// A conversation is preempted, its blocks are pushed out to the NVMe tier by other work, and
/// it comes back: the restored blocks give the same logits as a conversation never interrupted.
#[test]
fn blocks_spilled_to_nvme_and_restored_give_the_same_answers() {
    let (model, weights) = model();
    // Twelve tier-0 slots: a 70-token conversation needs five, and at the default watermarks
    // the cache keeps four free once it has had a chance to demote.
    let mut be = backend(&weights, 12);
    let mut rig = rig(&be, &RigOpts::default());
    let mut rng = Rng::new(42);
    let story = rng.tokens(70, model.spec.vocab);

    let (seq, matched) = rig.begin(&story);
    assert_eq!(matched, 0);
    rig.feed_prompt(&mut be, seq, &story, 0, 24);
    let first_answer = be.logits(0).unwrap().to_vec();
    assert_eq!(first_answer, reference(&weights, &story));
    rig.cache.release(seq).unwrap();

    // Other conversations fill tier 0 until the story's blocks have all gone to NVMe.
    for i in 0..6 {
        let other = rng.tokens(60 + i, model.spec.vocab);
        let (seq, matched) = rig.begin(&other);
        rig.feed_prompt(&mut be, seq, &other, matched, 32);
        rig.cache.release(seq).unwrap();
        rig.cache.wait_io().unwrap();
    }
    let before = rig.cache.stats();
    assert!(before.spilled >= 4, "{before:?}");
    assert_eq!(before.restored, 0);

    // The story continues: its four sealed blocks come back from the file. A sequence reuses
    // only as many cached blocks as tier 0 has room for at that moment, so the cache is given
    // its housekeeping turn first, as the scheduler gives it one every iteration.
    let mut longer = story.clone();
    longer.extend(rng.tokens(9, model.spec.vocab));
    rig.cache.maintain().unwrap();
    rig.cache.wait_io().unwrap();
    let (seq, matched) = rig.begin(&longer);
    assert_eq!(
        matched, 64,
        "the four sealed blocks of the story are reused"
    );
    let after = rig.cache.stats();
    assert!(after.restored >= 4, "{after:?}");
    rig.feed_prompt(&mut be, seq, &longer, matched, 4);
    assert_eq!(be.logits(0).unwrap(), &reference(&weights, &longer)[..]);

    // And keeps going, one token at a time, while the cache keeps demoting behind it.
    for step in 0..20u32 {
        let token = [(step * 3 + 1) % model.spec.vocab];
        rig.step(
            &mut be,
            &[RigRow {
                seq,
                tokens: &token,
                decode: true,
            }],
        )
        .unwrap();
        longer.push(token[0]);
        assert_eq!(
            be.logits(0).unwrap(),
            &reference(&weights, &longer)[..],
            "step {step}"
        );
    }
    rig.cache.release(seq).unwrap();
    rig.cache.wait_io().unwrap();
    rig.cache.audit().unwrap();
    assert_eq!(rig.cache.stats().io_errors, 0);
}

/// The same with tight watermarks and two conversations that take turns being preempted, so
/// blocks are restored repeatedly and some are restored while the other conversation computes.
#[test]
fn two_conversations_take_turns_through_the_nvme_tier() {
    let (model, weights) = model();
    let mut be = backend(&weights, 8);
    let opts = RigOpts {
        watermarks: Watermarks {
            low_pct: 25,
            high_pct: 50,
            critical_pct: 90,
        },
        ..RigOpts::default()
    };
    let mut rig = rig(&be, &opts);
    let mut rng = Rng::new(43);
    let mut texts = [
        rng.tokens(50, model.spec.vocab),
        rng.tokens(66, model.spec.vocab),
    ];
    for round in 0..4 {
        for (who, text) in texts.iter_mut().enumerate() {
            let (seq, matched) = rig.begin(text);
            if round > 0 {
                assert!(
                    matched >= 48,
                    "round {round}, conversation {who}: reused {matched}"
                );
            }
            rig.feed_prompt(&mut be, seq, text, matched, 16);
            assert_eq!(
                be.logits(0).unwrap(),
                &reference(&weights, text)[..],
                "round {round}, conversation {who}"
            );
            let token = rig.result.sampled_tokens[0].1;
            text.push(token);
            text.extend(rng.tokens(7, model.spec.vocab));
            rig.cache.release(seq).unwrap();
        }
    }
    rig.cache.wait_io().unwrap();
    let stats = rig.cache.stats();
    assert!(stats.spilled >= 6 && stats.restored >= 6, "{stats:?}");
    rig.cache.audit().unwrap();
}

#[test]
fn the_block_copies_of_the_trait_move_whole_blocks() {
    let (_, weights) = model();
    let mut be = backend(&weights, 4);
    let slot_bytes = be.kv_pool().unwrap().slot_bytes();
    let block: Vec<u8> = (0..slot_bytes).map(|i| (i * 7 % 253) as u8).collect();
    let mut back = vec![0u8; slot_bytes];
    // SAFETY: both buffers outlive the calls, which complete before returning on this backend.
    unsafe {
        let fence = be
            .copy_kv_block_async(block.as_ptr(), 2, slot_bytes)
            .unwrap();
        assert!(be.poll_fence(fence));
        be.copy_kv_slot(2, 3).unwrap();
        let fence = be
            .read_kv_block_async(3, back.as_mut_ptr(), slot_bytes)
            .unwrap();
        assert!(be.poll_fence(fence));
    }
    assert_eq!(back, block);
    // SAFETY: as above; these calls are refused before touching memory.
    unsafe {
        assert!(
            be.copy_kv_block_async(block.as_ptr(), 4, slot_bytes)
                .is_err()
        );
        assert!(
            be.read_kv_block_async(0, back.as_mut_ptr(), slot_bytes + 1)
                .is_err()
        );
    }
    assert!(be.copy_kv_slot(0, 9).is_err());
}
