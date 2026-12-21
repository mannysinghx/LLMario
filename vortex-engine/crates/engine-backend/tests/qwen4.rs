//! Qwen4 (`qwen4exp`) on the CPU backend, without llama.cpp: what its recipe builds, what is
//! refused and why, and the rules of the per-sequence state slots. The forward pass itself is
//! checked against llama.cpp in `llamacpp_parity.rs`.

mod common;

use common::qwen4::*;
use common::*;
use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::{
    BackendOptions, ComputeBackend, Connect, FeedForward, Head, Inject, KvDtype, Mixer,
    ModelWeights, Pair, Residual, RowAdviceStats,
};
use engine_core::{EngineError, ModelArch};
use engine_proto::{ExecutionBatch, ExecutionResult};
use engine_weights::Dtype;
use std::sync::Arc;

const SLOTS: u32 = 32;

fn options() -> BackendOptions {
    BackendOptions {
        block_tokens: 16,
        kv_dtype: KvDtype::F32,
        max_batch_tokens: 64,
        max_batch_rows: 4,
        max_context: TOP_K as usize,
        state_slots: 2,
    }
}

fn backend(weights: &Arc<ModelWeights>, threads: usize) -> CpuBackend {
    let mut be =
        CpuBackend::with_threads(weights.clone(), options(), SimdLevel::best(), threads).unwrap();
    let bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(SLOTS as usize, bytes).unwrap();
    be
}

/// The backends the slot and chunk tests run on: the CPU with `threads` threads, and Metal.
fn backends(weights: &Arc<ModelWeights>, threads: usize) -> Vec<Box<dyn ComputeBackend>> {
    #[allow(unused_mut)]
    let mut all: Vec<Box<dyn ComputeBackend>> = vec![Box::new(backend(weights, threads))];
    #[cfg(target_os = "macos")]
    {
        let mut be = engine_backend::metal::MetalBackend::new(weights.clone(), options()).unwrap();
        let bytes = be.kv_layout().block_bytes();
        be.alloc_kv_pool(SLOTS as usize, bytes).unwrap();
        all.push(Box::new(be));
    }
    all
}

fn seq(state: u32) -> Seq {
    Seq {
        state_slot: Some(state),
        ..Seq::default()
    }
}

/// Feeds `prompt` in chunks of `chunk` tokens (its last token as a decode row of its own),
/// then decodes `steps` tokens of `stream`. Returns every decode row's logits.
fn run(
    be: &mut dyn ComputeBackend,
    driver: &mut Driver,
    s: &mut Seq,
    prompt: &[u32],
    chunk: usize,
    stream: &[u32],
) -> Vec<f32> {
    let mut out = Vec::new();
    let (body, last) = prompt.split_at(prompt.len() - 1);
    if chunk >= body.len() {
        // The whole body and the last token in one batch.
        let mut work = [Work {
            seq: s,
            tokens: body,
            decode: false,
        }];
        driver.run_with_draft(be, &mut work, Drafted::RowOf(0), last);
    } else {
        for c in body.chunks(chunk) {
            driver.run(
                be,
                &mut [Work {
                    seq: s,
                    tokens: c,
                    decode: false,
                }],
            );
        }
        driver.run(
            be,
            &mut [Work {
                seq: s,
                tokens: last,
                decode: true,
            }],
        );
    }
    out.extend_from_slice(be.logits(driver.batch.num_rows() - 1).unwrap());
    for t in stream {
        driver.run(
            be,
            &mut [Work {
                seq: s,
                tokens: std::slice::from_ref(t),
                decode: true,
            }],
        );
        out.extend_from_slice(be.logits(0).unwrap());
    }
    out
}

fn tokens(seed: u64, n: usize) -> Vec<u32> {
    let mut t = Rng::new(seed).tokens(n, VOCAB);
    // The n-gram hash's end-of-sequence token, so its window is cut too.
    t[n / 3] = PLE_EOS;
    t
}

/// The forward pass of both tiny models, both kernel sets and 1 or 4 threads, against
/// llama.cpp's logits committed in `tests/fixtures/qwen4-llamacpp.f32`.
#[test]
fn both_layouts_match_the_llama_cpp_fixture() {
    let bytes = std::fs::read(fixture_path()).expect("the committed fixture");
    let want: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let per_model = FIXTURE_ROWS * VOCAB as usize;
    assert_eq!(want.len(), 2 * per_model);
    for (m, spec) in [Qwen4Spec::joined(), Qwen4Spec::split()].iter().enumerate() {
        let weights = Arc::new(write_qwen4(spec).open());
        for (level, threads) in [
            (SimdLevel::best(), 1),
            (SimdLevel::Scalar, 1),
            (SimdLevel::best(), 4),
        ] {
            let mut be =
                CpuBackend::with_threads(weights.clone(), options(), level, threads).unwrap();
            let bytes = be.kv_layout().block_bytes();
            be.alloc_kv_pool(8, bytes).unwrap();
            let got = fixture_engine(&mut be);
            assert_eq!(got.len(), per_model);
            let worst = got
                .iter()
                .zip(&want[m * per_model..][..per_model])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst <= 1e-4,
                "{spec:?}, {level:?}, {threads} threads: {worst:e}"
            );
        }
    }
}

#[test]
fn the_recipe_reads_both_layouts() {
    for spec in [Qwen4Spec::joined(), Qwen4Spec::split()] {
        let w = write_qwen4(&spec).open();
        let c = w.config();
        assert_eq!(c.arch, ModelArch::Qwen4Exp);
        assert_eq!(c.kv_layers(), 1);
        assert_eq!(w.residual(), Residual::Hyper { streams: STREAMS });
        assert_eq!(w.cpu_only(), Some("hyper-connections"));
        let Head::Hyper(head) = w.head() else {
            panic!("a hyper-connection head");
        };
        assert!(matches!(head.inject, Inject::None));
        let mut states = Vec::new();
        for (i, layer) in w.layers().iter().enumerate() {
            assert_eq!(layer.ple.is_some(), i as u32 == PLE_LAYER, "layer {i}");
            for connect in [&layer.mixer_in, &layer.ffn_in] {
                let Connect::Hyper(h) = connect else {
                    panic!("hyper-connection mixes");
                };
                assert_eq!(h.norm.len(), STREAMS * HIDDEN);
                match &h.inject {
                    Inject::InDown => assert!(spec.joined && h.down.rows == RANK + STREAMS),
                    Inject::Separate(m) => assert!(!spec.joined && m.rows == STREAMS),
                    Inject::None => panic!("a block's mix has an inject"),
                }
            }
            match &layer.mixer {
                Mixer::Kimi(_) => panic!("unexpected Kimi layer"),
                Mixer::DeltaNet(d) => {
                    states.push(d.state);
                    assert_eq!(matches!(d.qkvz, Pair::Joined(_)), spec.joined);
                    assert_eq!(matches!(d.beta_alpha, Pair::Joined(_)), spec.joined);
                    assert_eq!(d.conv.len(), (2 * K_HEADS + V_HEADS) * SSM_DIM * CONV);
                }
                Mixer::Attention(a) => {
                    assert_eq!(i, LAYERS - 1);
                    assert!(a.output_gate && a.q_norm.is_some() && a.k_norm.is_some());
                    assert_eq!(
                        (a.q.rows, a.rope_dims, a.kv_layer),
                        (2 * HEADS * HEAD_DIM, ROPE_DIMS, 0)
                    );
                    assert_eq!(a.scale, 1.0 / (HEAD_DIM as f32).sqrt());
                }
            }
            let FeedForward::Moe(m) = &layer.ffn else {
                panic!("experts in every layer");
            };
            assert_eq!((m.experts.len(), m.experts_per_token), (EXPERTS, 2));
            let shared = m.shared.as_ref().expect("a shared expert");
            assert_eq!(
                (shared.ffn.gate.rows, shared.gate.len()),
                (SHARED_WIDTH, HIDDEN)
            );
        }
        assert_eq!(states, [0, 1, 2]);
        let ple = w.layers()[PLE_LAYER as usize].ple.as_ref().unwrap();
        assert_eq!(ple.table_scale, if spec.joined { 0.5 } else { 1.0 });
        assert_eq!(ple.conv.len(), STREAMS * HIDDEN * PLE_CONV);
    }
}

#[test]
fn the_recipe_names_what_is_missing() {
    let err = |spec: &Qwen4Spec, omit: &[&str]| {
        let m = write_qwen4_without(spec, omit);
        ModelWeights::open(&m.path)
            .expect_err("refused")
            .to_string()
    };
    let text = err(&Qwen4Spec::split(), &["blk.2.ssm_a"]);
    assert!(text.contains("blk.2.ssm_a"), "{text}");
    let text = err(&Qwen4Spec::joined(), &["blk.0.attn_qkv_gate.weight"]);
    assert!(
        text.contains("neither `blk.0.attn_qkv_gate.weight` nor `blk.0.attn_qkv.weight`"),
        "{text}"
    );
    let text = err(&Qwen4Spec::joined(), &["output_hc_down.weight"]);
    assert!(text.contains("output_hc_down.weight"), "{text}");
    let text = err(&Qwen4Spec::joined(), &["per_layer_token_embd.weight"]);
    assert!(text.contains("per_layer_token_embd.weight"), "{text}");
    for name in [
        "blk.3.indexer.q_proj.weight",
        "blk.3.indexer.k_proj.weight",
        "blk.3.indexer.q_norm.weight",
        "blk.3.indexer.k_norm.weight",
    ] {
        let text = err(&Qwen4Spec::split(), &[name]);
        assert!(text.contains(name), "{text}");
    }
}

#[test]
fn backends_refuse_what_they_cannot_run() {
    let weights = Arc::new(write_qwen4(&Qwen4Spec::joined()).open());
    let new = |opts| CpuBackend::with_simd(weights.clone(), opts, SimdLevel::Scalar);
    // No state slots.
    let err = new(BackendOptions {
        state_slots: 0,
        ..options()
    })
    .err()
    .unwrap();
    assert!(
        matches!(&err, EngineError::Config(m) if m.contains("state_slots")),
        "{err}"
    );
    // A context past the indexer's budget is sparse attention, not a refusal (stage 6).
    assert!(
        new(BackendOptions {
            max_context: TOP_K as usize + 1,
            ..options()
        })
        .is_ok()
    );
    // A model with no recurrent state does not take slots.
    let dense = Arc::new(write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::F32)).open());
    let err = CpuBackend::with_simd(dense, options(), SimdLevel::Scalar)
        .err()
        .unwrap();
    assert!(matches!(err, EngineError::Config(_)), "{err}");

    // Metal runs Qwen4's blocks (stage 7 part D), within the indexer's budget and past it.
    // Vulkan names what it does not run.
    #[cfg(target_os = "macos")]
    {
        use engine_backend::metal::MetalBackend;
        assert!(MetalBackend::new(weights.clone(), options()).is_ok());
        let past = BackendOptions {
            max_context: TOP_K as usize + POOL as usize,
            ..options()
        };
        assert!(MetalBackend::new(weights.clone(), past).is_ok());
    }
    if std::env::var_os("VORTEX_VULKAN_LOADER").is_some() || cfg!(target_os = "linux") {
        let err = engine_backend::vulkan::VulkanBackend::new(weights.clone(), options())
            .err()
            .expect("Vulkan refuses");
        assert!(err.to_string().contains("hyper-connections"), "{err}");
    }
}

#[test]
fn chunks_and_threads_change_no_bit() {
    let weights = Arc::new(write_qwen4(&Qwen4Spec::joined()).open());
    let prompt = tokens(5, 45);
    let stream = tokens(6, 12);
    // On each backend, every chunking gives the same bits; the backends agree to 1e-4.
    let mut first = Vec::new();
    for b in 0..backends(&weights, 1).len() {
        let mut results = Vec::new();
        for (chunk, threads) in [(64, 1), (7, 1), (1, 1), (13, 4)] {
            let mut be = backends(&weights, threads).swap_remove(b);
            let mut driver = Driver::new(16, SLOTS);
            let mut s = seq(1);
            results.push(run(&mut *be, &mut driver, &mut s, &prompt, chunk, &stream));
        }
        assert!(results[0].iter().all(|x| x.is_finite()));
        for (i, r) in results.iter().enumerate().skip(1) {
            assert!(r == &results[0], "backend {b}: run {i} differs");
        }
        if b == 0 {
            first = results.swap_remove(0);
        } else {
            let worst = first
                .iter()
                .zip(&results[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(worst <= 1e-4, "backend {b}: {worst:e} from the CPU");
        }
    }
}

/// Every row the embedding and n-gram gathers read is hinted to the OS before it is read,
/// each exactly once a token, on the CPU (1 and 4 threads) and on Metal; with the hints off
/// none is, and the logits are the same bits either way.
#[cfg(unix)]
#[test]
fn row_advice_covers_the_rows_read_and_changes_no_bit() {
    let weights = Arc::new(write_qwen4(&Qwen4Spec::joined()).open());
    let q = weights.config().qwen4.as_ref().unwrap();
    let heads = u64::from(q.ple.as_ref().unwrap().num_heads());
    let prompt = tokens(5, 45);
    let stream = tokens(6, 12);
    // In chunks of 7, every token of the prompt and the stream is in exactly one batch.
    let t = (prompt.len() + stream.len()) as u64;
    let want = |on: bool| RowAdviceStats {
        embed_rows: if on { t } else { 0 },
        ngram_rows: if on { t * heads } else { 0 },
        ..RowAdviceStats::default()
    };
    let go = |be: &mut dyn ComputeBackend| {
        let mut driver = Driver::new(16, SLOTS);
        run(be, &mut driver, &mut seq(1), &prompt, 7, &stream)
    };
    for threads in [1, 4] {
        let mut logits = Vec::new();
        for on in [true, false] {
            let mut be = backend(&weights, threads);
            be.set_row_advice(on);
            logits.push(go(&mut be));
            assert_eq!(
                be.row_advice(),
                want(on),
                "CPU, {threads} threads, hints {on}"
            );
        }
        assert!(
            logits[0] == logits[1],
            "CPU, {threads} threads: the hints changed bits"
        );
    }
    #[cfg(target_os = "macos")]
    {
        let mut logits = Vec::new();
        for on in [true, false] {
            let mut be =
                engine_backend::metal::MetalBackend::new(weights.clone(), options()).unwrap();
            let bytes = be.kv_layout().block_bytes();
            be.alloc_kv_pool(SLOTS as usize, bytes).unwrap();
            be.set_row_advice(on);
            logits.push(go(&mut be));
            assert_eq!(be.row_advice(), want(on), "Metal, hints {on}");
        }
        assert!(logits[0] == logits[1], "Metal: the hints changed bits");
    }
}

/// Two sequences in one batch, each in its own slot, give what each gives alone.
#[test]
fn slots_keep_sequences_apart() {
    let weights = Arc::new(write_qwen4(&Qwen4Spec::split()).open());
    let (pa, pb) = (tokens(8, 20), tokens(9, 30));
    for b in 0..backends(&weights, 1).len() {
        let alone = |p: &[u32], slot: u32| {
            let mut be = backends(&weights, 1).swap_remove(b);
            let mut driver = Driver::new(16, SLOTS);
            let mut s = seq(slot);
            run(&mut *be, &mut driver, &mut s, p, 64, &[])
        };
        let (want_a, want_b) = (alone(&pa, 0), alone(&pb, 1));
        let mut be = backends(&weights, 1).swap_remove(b);
        slots_apart(&mut *be, &pa, &pb, &want_a, &want_b);
    }
}

fn slots_apart(
    be: &mut dyn ComputeBackend,
    pa: &[u32],
    pb: &[u32],
    want_a: &[f32],
    want_b: &[f32],
) {
    let mut driver = Driver::new(16, SLOTS);
    let (mut a, mut b) = (seq(0), seq(1));
    driver.run(
        be,
        &mut [
            Work {
                seq: &mut a,
                tokens: &pa[..19],
                decode: false,
            },
            Work {
                seq: &mut b,
                tokens: &pb[..29],
                decode: false,
            },
        ],
    );
    driver.run(
        be,
        &mut [
            Work {
                seq: &mut a,
                tokens: &pa[19..],
                decode: true,
            },
            Work {
                seq: &mut b,
                tokens: &pb[29..],
                decode: true,
            },
        ],
    );
    assert!(be.logits(0).unwrap() == want_a);
    assert!(be.logits(1).unwrap() == want_b);
}

/// A batch that breaks a slot's rules is refused before it changes anything; a slot that starts
/// again at position 0 is as good as new.
#[test]
fn state_slot_rules_are_enforced() {
    let weights = Arc::new(write_qwen4(&Qwen4Spec::joined()).open());
    let prompt = tokens(11, 20);
    let stream = tokens(12, 4);
    for b in 0..backends(&weights, 1).len() {
        let want = {
            let mut be = backends(&weights, 1).swap_remove(b);
            let mut driver = Driver::new(16, SLOTS);
            let mut s = seq(0);
            run(&mut *be, &mut driver, &mut s, &prompt, 64, &stream)
        };
        let mut be = backends(&weights, 1).swap_remove(b);
        slot_rules(&mut *be, &prompt, &stream, &want);
    }
}

fn slot_rules(be: &mut dyn ComputeBackend, prompt: &[u32], stream: &[u32], want: &[f32]) {
    let mut driver = Driver::new(16, SLOTS);
    // Another sequence in the slot first: starting at 0 again clears it.
    let mut other = seq(0);
    run(be, &mut driver, &mut other, &tokens(13, 9), 64, &[]);

    let mut s = seq(0);
    let (body, last) = prompt.split_at(prompt.len() - 1);
    driver.run(
        be,
        &mut [Work {
            seq: &mut s,
            tokens: body,
            decode: false,
        }],
    );

    let mut out = ExecutionResult::with_capacity(4);
    let mut refused = |batch: &ExecutionBatch, be: &mut dyn ComputeBackend, what: &str| {
        let err = be.execute_batch_into(batch, &mut out).expect_err(what);
        assert!(matches!(err, EngineError::Protocol(_)), "{what}: {err}");
        err.to_string()
    };
    let row = |batch: &mut ExecutionBatch, s: &Seq, first: u32, token: u32, state: Option<u32>| {
        let b = 16;
        let slot = s.table[(first / b) as usize] * b + first % b;
        match state {
            Some(state) => {
                batch.push_row_with_state(first, &[token], &[slot], &s.table, true, state)
            }
            None => batch.push_row(first, &[token], &[slot], &s.table, true),
        }
        .unwrap();
    };
    let p = s.tokens.len() as u32;
    let mut batch = ExecutionBatch::with_capacity(8, 4, 64);
    // Out of step: the slot is at `p`, not `p - 3` (a draft cannot be wound back).
    row(&mut batch, &s, p - 3, 1, Some(0));
    let text = refused(&batch, be, "a row behind its slot");
    assert!(text.contains("cannot be wound back"), "{text}");
    // A slot that was never started.
    batch.clear();
    row(&mut batch, &s, p - 1, 1, Some(1));
    let text = refused(&batch, be, "a slot with no state");
    assert!(text.contains("no state to continue"), "{text}");
    // A slot the backend does not have.
    batch.clear();
    row(&mut batch, &s, 0, 1, Some(2));
    refused(&batch, be, "a slot past the backend's");
    // No slot at all.
    batch.clear();
    row(&mut batch, &s, p, 1, None);
    let text = refused(&batch, be, "a row without a slot");
    assert!(text.contains("needs a state slot"), "{text}");
    // A slot restarted after an earlier row of the same batch used it.
    batch.clear();
    row(&mut batch, &s, p, 1, Some(0));
    row(&mut batch, &s, 0, 1, Some(0));
    let text = refused(&batch, be, "a restart mid-batch");
    assert!(
        text.contains("an earlier row of the batch uses it"),
        "{text}"
    );

    // None of that changed the slot: the sequence goes on as if it had not happened.
    let mut got = Vec::new();
    driver.run(
        be,
        &mut [Work {
            seq: &mut s,
            tokens: last,
            decode: true,
        }],
    );
    got.extend_from_slice(be.logits(0).unwrap());
    for t in stream {
        driver.run(
            be,
            &mut [Work {
                seq: &mut s,
                tokens: std::slice::from_ref(t),
                decode: true,
            }],
        );
        got.extend_from_slice(be.logits(0).unwrap());
    }
    assert!(got == want);
}

/// Options for [`Qwen4Spec::sparse`]: a context well past its budget, and a state slot for each
/// of the fixture's sequences.
fn sparse_options() -> BackendOptions {
    BackendOptions {
        max_context: 256,
        state_slots: SPARSE_PROMPTS.len(),
        ..options()
    }
}

fn sparse_backend(weights: &Arc<ModelWeights>, level: SimdLevel, threads: usize) -> CpuBackend {
    let mut be =
        CpuBackend::with_threads(weights.clone(), sparse_options(), level, threads).unwrap();
    let bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(SLOTS as usize, bytes).unwrap();
    be
}

/// Sparse attention (stage 6) against llama.cpp's logits committed in
/// `tests/fixtures/qwen4-sparse-llamacpp.f32`: every position of four prompts on both sides of
/// the budget, and four decodes each, with both kernel sets and 1 or 4 threads. No choice may
/// have been decided by a tie, which llama.cpp breaks its own way.
#[test]
fn sparse_attention_matches_the_llama_cpp_fixture() {
    let bytes = std::fs::read(sparse_fixture_path()).expect("the committed fixture");
    let want: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(want.len(), SPARSE_ROWS * VOCAB as usize);
    let weights = Arc::new(write_qwen4(&Qwen4Spec::sparse()).open());
    for (level, threads) in [
        (SimdLevel::best(), 1),
        (SimdLevel::Scalar, 1),
        (SimdLevel::best(), 4),
    ] {
        let mut be = sparse_backend(&weights, level, threads);
        let got = sparse_engine(&mut be);
        assert_eq!(got.len(), want.len());
        let row = VOCAB as usize;
        let errs: Vec<f32> = got
            .chunks_exact(row)
            .zip(want.chunks_exact(row))
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f32::max)
            })
            .collect();
        let worst = errs.iter().copied().fold(0.0f32, f32::max);
        let bad: Vec<usize> = (0..errs.len()).filter(|&r| errs[r] > 1e-4).collect();
        assert!(
            worst <= 1e-4,
            "{level:?}, {threads} threads: {worst:e}; {} rows over, the first {:?}",
            bad.len(),
            &bad[..bad.len().min(12)]
        );
        let (choices, ties) = be.sparse_choices();
        // Positions 19 on choose, in each sequence's prompt and 4 decodes: 4 + 5 + 6 + 185.
        assert_eq!(choices, 200);
        assert_eq!(ties, 0, "a tie decided {ties} of {choices} choices");
    }
}

/// Up to its budget an indexed layer chooses every position, in order: the logits are those of
/// the same weights with dense attention, to the bit. Past it they are not.
#[test]
fn below_the_budget_sparse_attention_is_dense_to_the_bit() {
    let run = |spec: Qwen4Spec| {
        let weights = Arc::new(write_qwen4(&spec).open());
        let mut be = sparse_backend(&weights, SimdLevel::best(), 1);
        sparse_engine(&mut be)
    };
    let (sparse, dense) = (run(Qwen4Spec::sparse()), run(Qwen4Spec::sparse().dense()));
    let row = VOCAB as usize;
    // The first prompt's 19 positions are all within the budget (16 + 3).
    assert!(sparse[..19 * row] == dense[..19 * row]);
    assert!(sparse != dense, "sparse attention changed nothing");
    // The bigger budget of the other tiny models covers their whole fixture.
    for spec in [Qwen4Spec::joined(), Qwen4Spec::split()] {
        let logits = |spec: Qwen4Spec| {
            let weights = Arc::new(write_qwen4(&spec).open());
            fixture_engine(&mut backend(&weights, 1))
        };
        assert!(logits(spec) == logits(spec.dense()), "{spec:?}");
    }
}

/// Dense attention by request (`with_dense_attention`, for checks on the real model) is the
/// dense twin's to the bit, past the budget too, and makes no sparse choice.
#[test]
fn dense_attention_by_request_is_the_dense_twin() {
    let weights = Arc::new(write_qwen4(&Qwen4Spec::sparse()).open());
    let mut be =
        CpuBackend::with_dense_attention(weights, sparse_options(), SimdLevel::best(), 4).unwrap();
    let bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(SLOTS as usize, bytes).unwrap();
    let forced = sparse_engine(&mut be);
    assert_eq!(be.sparse_choices(), (0, 0));
    let twin = Arc::new(write_qwen4(&Qwen4Spec::sparse().dense()).open());
    let dense = sparse_engine(&mut sparse_backend(&twin, SimdLevel::best(), 1));
    assert!(forced == dense, "dense by request is not the dense twin");
}

/// Past the budget, chunks of the prompt and threads still change no bit.
#[test]
fn sparse_chunks_and_threads_change_no_bit() {
    let weights = Arc::new(write_qwen4(&Qwen4Spec::sparse()).open());
    let prompt = tokens(8, 150);
    let stream = tokens(9, 12);
    let mut results = Vec::new();
    for (chunk, threads) in [(64, 1), (7, 1), (1, 1), (13, 4)] {
        let mut be = sparse_backend(&weights, SimdLevel::best(), threads);
        let mut driver = Driver::new(16, SLOTS);
        let mut s = seq(1);
        results.push(run(&mut be, &mut driver, &mut s, &prompt, chunk, &stream));
    }
    assert!(results[0].iter().all(|x| x.is_finite()));
    for (i, r) in results.iter().enumerate().skip(1) {
        assert!(r == &results[0], "run {i} differs");
    }
}

/// Sparse attention on Metal (stage 7 part D3): the sparse fixture against llama.cpp's logits
/// and the CPU's, with f32 keys; the same choices (200, none decided by a tie); with f16 keys
/// against the CPU's; and chunks of a prompt past the budget change no bit.
#[cfg(target_os = "macos")]
#[test]
fn metal_sparse_attention_matches_llama_cpp_and_the_cpu() {
    use engine_backend::metal::MetalBackend;
    let bytes = std::fs::read(sparse_fixture_path()).expect("the committed fixture");
    let want: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let weights = Arc::new(write_qwen4(&Qwen4Spec::sparse()).open());
    let metal = |opts: BackendOptions| {
        let mut be = MetalBackend::new(weights.clone(), opts).unwrap();
        let bytes = be.kv_layout().block_bytes();
        be.alloc_kv_pool(SLOTS as usize, bytes).unwrap();
        be
    };
    let worst = |a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    for kv in [KvDtype::F32, KvDtype::F16] {
        let opts = BackendOptions {
            kv_dtype: kv,
            ..sparse_options()
        };
        let mut be = metal(opts);
        let got = sparse_engine(&mut be);
        let mut cpu =
            CpuBackend::with_threads(weights.clone(), opts, SimdLevel::best(), 4).unwrap();
        let bytes = cpu.kv_layout().block_bytes();
        cpu.alloc_kv_pool(SLOTS as usize, bytes).unwrap();
        let reference = sparse_engine(&mut cpu);
        let (vs_llama, vs_cpu) = (worst(&got, &want), worst(&got, &reference));
        println!(
            "Metal sparse, {kv:?} keys: largest logit difference {vs_llama:.2e} from llama.cpp, \
             {vs_cpu:.2e} from the CPU; choices {:?}",
            be.sparse_choices()
        );
        assert_eq!(be.sparse_choices(), cpu.sparse_choices());
        assert_eq!(be.sparse_choices(), (200, 0));
        assert!(vs_cpu <= 1e-4, "{kv:?}: {vs_cpu:e} from the CPU");
        if kv == KvDtype::F32 {
            assert!(vs_llama <= 1e-4, "{vs_llama:e} from llama.cpp");
        }
    }
    let prompt = tokens(8, 150);
    let stream = tokens(9, 12);
    let mut results = Vec::new();
    for chunk in [64, 7, 1, 13] {
        let mut be = metal(sparse_options());
        let mut driver = Driver::new(16, SLOTS);
        let mut s = seq(1);
        results.push(run(&mut be, &mut driver, &mut s, &prompt, chunk, &stream));
    }
    assert!(results[0].iter().all(|x| x.is_finite()));
    for (i, r) in results.iter().enumerate().skip(1) {
        assert!(r == &results[0], "chunking {i} differs");
    }
}

/// Every group scoring the same (the indexer's keys are zero): past the budget the tie rule
/// alone chooses, the earlier groups winning. Metal chooses as the CPU does, with as many ties.
#[cfg(target_os = "macos")]
#[test]
fn metal_equal_group_scores_choose_the_earlier_groups() {
    use engine_backend::metal::MetalBackend;
    let weights = Arc::new(write_qwen4(&Qwen4Spec::sparse().flat_index()).open());
    let mut metal = MetalBackend::new(weights.clone(), sparse_options()).unwrap();
    let bytes = metal.kv_layout().block_bytes();
    metal.alloc_kv_pool(SLOTS as usize, bytes).unwrap();
    let got = sparse_engine(&mut metal);
    let mut cpu = sparse_backend(&weights, SimdLevel::best(), 4);
    let want = sparse_engine(&mut cpu);
    let worst = got
        .iter()
        .zip(&want)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let (choices, ties) = cpu.sparse_choices();
    println!(
        "equal scores: {choices} choices, {ties} decided by a tie; largest difference {worst:.2e}"
    );
    assert_eq!(choices, 200);
    assert_eq!(ties, choices, "every choice is a tie");
    assert_eq!(metal.sparse_choices(), (choices, ties));
    assert!(worst <= 1e-4, "{worst:e} from the CPU");
}
