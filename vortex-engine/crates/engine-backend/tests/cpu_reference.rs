//! The CPU backend against the oracle: every weight format, every model family, both sources,
//! both KV element types and both block sizes; prefill, decode, batching and forks.

mod common;

use common::*;
use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::dequant::DECODED_WEIGHT_DTYPES;
use engine_backend::{BackendOptions, ComputeBackend, KvDtype, ModelWeights};
use engine_core::ModelArch;
use engine_weights::Dtype;
use std::sync::Arc;

const POOL_SLOTS: u32 = 64;

fn options(block_tokens: u32, kv_dtype: KvDtype) -> BackendOptions {
    BackendOptions {
        block_tokens,
        kv_dtype,
        max_batch_tokens: 96,
        max_batch_rows: 8,
        max_context: 128,
        state_slots: 0,
    }
}

fn backend(weights: &Arc<ModelWeights>, opts: BackendOptions, level: SimdLevel) -> CpuBackend {
    let mut backend = CpuBackend::with_simd(weights.clone(), opts, level).unwrap();
    let block_bytes = backend.kv_layout().block_bytes();
    backend
        .alloc_kv_pool(POOL_SLOTS as usize, block_bytes)
        .unwrap();
    backend
}

/// The tolerance for `f32` arithmetic against the `f64` oracle. With half-float keys and values
/// both sides round the same quantities, but from inputs that differ in the last `f32` bits, so
/// an element now and then rounds to the neighbouring half: a relative step of 2^-11.
///
/// Measured on these models (2026-12-10): at most 5e-5 with `f32` keys and values and 1.4e-4
/// with half floats, for logits between about -3 and 3 that move by about 1 per token. Using
/// the wrong KV element type moves them by about 7e-4.
fn tolerance(kv: KvDtype) -> f64 {
    match kv {
        KvDtype::F32 => 1e-4,
        KvDtype::F16 => 1e-3,
    }
}

/// A prompt, then greedy decoding, checking the logits of every step against the oracle.
/// Returns the largest difference seen.
fn prompt_and_decode(
    model: &TinyModel,
    block_tokens: u32,
    kv: KvDtype,
    level: SimdLevel,
    prompt_len: usize,
    steps: usize,
) -> f64 {
    let weights = Arc::new(model.open());
    let oracle = Oracle::new(&weights, kv);
    let mut be = backend(&weights, options(block_tokens, kv), level);
    let mut driver = Driver::new(block_tokens, POOL_SLOTS);
    let prompt = Rng::new(model.spec.seed + 1).tokens(prompt_len, model.spec.vocab);
    let mut seq = driver.prompt(&mut be, &prompt);
    let mut worst = 0.0f64;
    for step in 0..=steps {
        let row = driver.batch.num_rows() - 1;
        let got = be.logits(row).expect("logits of the decode row");
        let want = oracle.logits(&seq.tokens);
        let diff = max_abs_diff64(got, &want);
        assert!(
            diff <= tolerance(kv),
            "{} {:?} {kv:?} B={block_tokens} step {step}: logits differ by {diff:e}",
            model.spec.dtype,
            model.spec.arch
        );
        worst = worst.max(diff);
        let token = driver.result.sampled_tokens[0].1;
        // The chosen token is the oracle's, unless the two best logits are closer than the
        // tolerance (then either is a correct answer).
        let best = argmax64(&want);
        assert!(
            token == best
                || (want[best as usize] - want[token as usize]).abs() <= 2.0 * tolerance(kv),
            "step {step}: chose {token}, the oracle {best}"
        );
        if step < steps {
            driver.decode(&mut be, &mut seq, token);
        }
    }
    assert_eq!(seq.tokens.len(), prompt_len + steps);
    worst
}

#[test]
fn every_weight_format_matches_the_oracle() {
    // Every format the CPU runs, Q5_K and IQ4_NL included (the GPUs run fewer).
    for dtype in DECODED_WEIGHT_DTYPES {
        for arch in [
            ModelArch::Llama3,
            ModelArch::Qwen25,
            ModelArch::Qwen3,
            ModelArch::Qwen3Moe,
        ] {
            let model = write_gguf(&TinySpec::for_dtype(arch, dtype));
            // 20 + 14 tokens: three blocks of 16, with the prompt ending inside the second.
            let worst = prompt_and_decode(&model, 16, KvDtype::F16, SimdLevel::Scalar, 20, 14);
            println!("{dtype} {arch:?}: largest logit difference {worst:.2e}");
        }
    }
}

/// Qwen 3's blocks on the CPU's best SIMD level too, with both KV element types: query and key
/// head norms, heads wider than the hidden size over the head count, and (for `qwen3moe`)
/// a mixture of experts in prefill batches large enough that every expert gets tokens.
#[test]
fn qwen3_blocks_match_the_oracle() {
    for arch in [ModelArch::Qwen3, ModelArch::Qwen3Moe] {
        let model = write_gguf(&TinySpec::small(arch, Dtype::F32));
        let w = model.open();
        assert_eq!(
            (w.config().q_dim(), w.config().hidden_size),
            (128, 64),
            "the query heads are wider than the hidden size"
        );
        for (level, kv) in [
            (SimdLevel::best(), KvDtype::F32),
            (SimdLevel::Scalar, KvDtype::F32),
            (SimdLevel::best(), KvDtype::F16),
        ] {
            let worst = prompt_and_decode(&model, 16, kv, level, 37, 20);
            println!("{arch:?} {level:?} {kv:?}: largest logit difference {worst:.2e}");
        }
    }
}

#[test]
fn kv_element_types_and_block_sizes() {
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::F32));
    for (b, kv) in [(16, KvDtype::F32), (32, KvDtype::F32), (32, KvDtype::F16)] {
        let worst = prompt_and_decode(&model, b, kv, SimdLevel::Scalar, 37, 30);
        println!("B={b} {kv:?}: largest logit difference {worst:.2e}");
    }
}

#[test]
fn safetensors_models_and_tied_output() {
    for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for arch in [ModelArch::Llama3, ModelArch::Qwen25] {
            let spec = TinySpec {
                tied: dtype == Dtype::F16,
                ..TinySpec::small(arch, dtype)
            };
            let model = write_safetensors(&spec);
            let weights = model.open();
            assert_eq!(weights.format(), "safetensors");
            assert_eq!(weights.config().tie_word_embeddings, spec.tied);
            assert_eq!(weights.output() == weights.embed(), spec.tied);
            prompt_and_decode(&model, 16, KvDtype::F16, SimdLevel::Scalar, 9, 10);
        }
    }
    // A tied GGUF simply has no `output.weight`.
    let spec = TinySpec {
        tied: true,
        ..TinySpec::small(ModelArch::Llama3, Dtype::Q8_0)
    };
    let model = write_gguf(&spec);
    assert!(model.open().config().tie_word_embeddings);
    prompt_and_decode(&model, 16, KvDtype::F16, SimdLevel::Scalar, 9, 10);
}

/// The same GGUF weights under the two families' rotary conventions give different logits: the
/// pairing is really applied, and really read from the source.
#[test]
fn rotary_pairing_follows_the_source() {
    use engine_backend::RopePairing;
    let llama = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::F32));
    let qwen = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::F32));
    let st = write_safetensors(&TinySpec::small(ModelArch::Llama3, Dtype::F32));
    assert_eq!(llama.open().rope_pairing(), RopePairing::Adjacent);
    assert_eq!(qwen.open().rope_pairing(), RopePairing::HalfSplit);
    assert_eq!(st.open().rope_pairing(), RopePairing::HalfSplit);

    // Same seed, same tensors (the safetensors file holds the same values as the llama GGUF).
    let prompt = Rng::new(3).tokens(12, 80);
    let mut logits = Vec::new();
    for model in [&llama, &st] {
        let weights = Arc::new(model.open());
        let mut be = backend(&weights, options(16, KvDtype::F32), SimdLevel::Scalar);
        let mut driver = Driver::new(16, POOL_SLOTS);
        driver.prompt(&mut be, &prompt);
        logits.push(be.logits(0).unwrap().to_vec());
    }
    assert!(max_abs_diff(&logits[0], &logits[1]) > 1e-2);
}

/// A prompt fed in one batch, in chunks, or one token at a time leaves the same bytes in the
/// pool and gives the same logits, bit for bit: prefill and decode are the same computation.
#[test]
fn chunked_prefill_equals_one_shot_prefill() {
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0));
    let weights = Arc::new(model.open());
    let prompt = Rng::new(11).tokens(41, model.spec.vocab);
    let mut runs: Vec<(Vec<f32>, Vec<u8>)> = Vec::new();
    for chunk in [41usize, 7, 1, 16] {
        let mut be = backend(&weights, options(16, KvDtype::F16), SimdLevel::Scalar);
        let mut driver = Driver::new(16, POOL_SLOTS);
        let mut seq = Seq::default();
        let (body, last) = prompt.split_at(40);
        for part in body.chunks(chunk) {
            driver.run(
                &mut be,
                &mut [Work {
                    seq: &mut seq,
                    tokens: part,
                    decode: false,
                }],
            );
            assert!(driver.result.sampled_tokens.is_empty());
            assert!(be.logits(0).is_none(), "a prefill row has no logits");
        }
        driver.run(
            &mut be,
            &mut [Work {
                seq: &mut seq,
                tokens: last,
                decode: true,
            }],
        );
        let pool = be.kv_pool().unwrap();
        let mut bytes = vec![0u8; pool.slot_bytes() * 3];
        for (i, &slot) in seq.table.iter().enumerate() {
            pool.read(
                slot,
                0,
                &mut bytes[i * pool.slot_bytes()..(i + 1) * pool.slot_bytes()],
            );
        }
        runs.push((be.logits(0).unwrap().to_vec(), bytes));
    }
    for (logits, bytes) in &runs[1..] {
        assert_eq!(logits, &runs[0].0);
        assert!(bytes == &runs[0].1, "the pool contents differ");
    }
    // The blocks really were written: no block of the sequence is still all zeros.
    assert!(
        runs[0]
            .1
            .chunks(4096)
            .filter(|c| c.iter().all(|&b| b == 0))
            .count()
            == 0
    );
}

/// Rows of a batch do not influence one another: a mixed batch (two prefill rows, three decode
/// rows) gives each sequence exactly what it gets when run alone.
#[test]
fn rows_of_a_batch_are_independent() {
    let model = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::Q4_0));
    let weights = Arc::new(model.open());
    let vocab = model.spec.vocab;
    let mut rng = Rng::new(21);
    let prompts: Vec<Vec<u32>> = [5usize, 18, 33, 16, 1]
        .iter()
        .map(|&n| rng.tokens(n, vocab))
        .collect();
    let extra: Vec<Vec<u32>> = [9usize, 20].iter().map(|&n| rng.tokens(n, vocab)).collect();
    let next: Vec<u32> = rng.tokens(3, vocab);

    // Alone: each sequence in its own backend.
    let mut alone_logits = Vec::new();
    for s in 2..5 {
        let mut be = backend(&weights, options(16, KvDtype::F16), SimdLevel::Scalar);
        let mut driver = Driver::new(16, POOL_SLOTS);
        let mut seq = Seq::default();
        if prompts[s].len() > 1 {
            let body = &prompts[s][..prompts[s].len() - 1];
            driver.run(
                &mut be,
                &mut [Work {
                    seq: &mut seq,
                    tokens: body,
                    decode: false,
                }],
            );
        }
        let last = &prompts[s][prompts[s].len() - 1..];
        driver.run(
            &mut be,
            &mut [Work {
                seq: &mut seq,
                tokens: last,
                decode: true,
            }],
        );
        driver.decode(&mut be, &mut seq, next[s - 2]);
        alone_logits.push(be.logits(0).unwrap().to_vec());
    }
    let mut alone_pool = Vec::new();
    for s in 0..2 {
        let mut be = backend(&weights, options(16, KvDtype::F16), SimdLevel::Scalar);
        let mut driver = Driver::new(16, POOL_SLOTS);
        let mut seq = Seq::default();
        driver.run(
            &mut be,
            &mut [Work {
                seq: &mut seq,
                tokens: &prompts[s],
                decode: false,
            }],
        );
        driver.run(
            &mut be,
            &mut [Work {
                seq: &mut seq,
                tokens: &extra[s],
                decode: false,
            }],
        );
        let pool = be.kv_pool().unwrap();
        let mut bytes = vec![0u8; pool.slot_bytes()];
        pool.read(*seq.table.last().unwrap(), 0, &mut bytes);
        alone_pool.push(bytes);
    }

    // Together: one backend, one pool, interleaved slots.
    let mut be = backend(&weights, options(16, KvDtype::F16), SimdLevel::Scalar);
    let mut driver = Driver::new(16, POOL_SLOTS);
    let mut seqs: Vec<Seq> = vec![Seq::default(); 5];
    {
        // Prompts: sequences 0 and 1 whole, the others up to their last token.
        let mut work: Vec<Work<'_>> = Vec::new();
        for (s, seq) in seqs.iter_mut().enumerate() {
            let n = if s < 2 {
                prompts[s].len()
            } else {
                prompts[s].len() - 1
            };
            if n > 0 {
                work.push(Work {
                    seq,
                    tokens: &prompts[s][..n],
                    decode: false,
                });
            }
        }
        driver.run(&mut be, &mut work);
    }
    {
        let mut work: Vec<Work<'_>> = Vec::new();
        for (s, seq) in seqs.iter_mut().enumerate().skip(2) {
            work.push(Work {
                seq,
                tokens: &prompts[s][prompts[s].len() - 1..],
                decode: true,
            });
        }
        driver.run(&mut be, &mut work);
    }
    {
        let mut work: Vec<Work<'_>> = Vec::new();
        let (head, tail) = seqs.split_at_mut(2);
        for (s, seq) in head.iter_mut().enumerate() {
            work.push(Work {
                seq,
                tokens: &extra[s],
                decode: false,
            });
        }
        for (s, seq) in tail.iter_mut().enumerate() {
            work.push(Work {
                seq,
                tokens: &next[s..s + 1],
                decode: true,
            });
        }
        driver.run(&mut be, &mut work);
    }
    assert_eq!(driver.batch.num_rows(), 5);
    assert_eq!(driver.batch.num_decode_seqs, 3);
    assert_eq!(driver.result.sampled_tokens.len(), 3);
    assert!(be.logits(0).is_none() && be.logits(1).is_none() && be.logits(5).is_none());
    for (d, alone) in alone_logits.iter().enumerate() {
        assert_eq!(driver.result.sampled_tokens[d].0, 2 + d as u64);
        assert_eq!(be.logits(2 + d).unwrap(), &alone[..], "decode row {d}");
    }
    let pool = be.kv_pool().unwrap();
    for s in 0..2 {
        let mut bytes = vec![0u8; pool.slot_bytes()];
        pool.read(*seqs[s].table.last().unwrap(), 0, &mut bytes);
        assert!(bytes == alone_pool[s], "prefill row {s}");
    }
}

/// A prefill row and the decode row of the same sequence may share a batch: the backend stores
/// every token's keys and values before any token attends.
#[test]
fn a_prompt_and_its_first_decode_step_in_one_batch() {
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::F16));
    let weights = Arc::new(model.open());
    let prompt = Rng::new(5).tokens(23, model.spec.vocab);

    let mut be = backend(&weights, options(16, KvDtype::F16), SimdLevel::Scalar);
    let mut driver = Driver::new(16, POOL_SLOTS);
    driver.prompt(&mut be, &prompt);
    let two_batches = be.logits(0).unwrap().to_vec();

    let mut be = backend(&weights, options(16, KvDtype::F16), SimdLevel::Scalar);
    let table = [0u32, 1];
    let slots: Vec<u32> = (0..23).collect();
    let mut batch = engine_proto::ExecutionBatch::with_capacity(64, 4, 16);
    batch.batch_id = 9;
    batch
        .push_row(0, &prompt[..22], &slots[..22], &table, false)
        .unwrap();
    batch
        .push_row(22, &prompt[22..], &slots[22..], &table, true)
        .unwrap();
    batch.validate(16).unwrap();
    let result = be.execute_batch(&batch).unwrap();
    assert_eq!(result.batch_id, 9);
    assert_eq!(result.sampled_tokens.len(), 1);
    assert_eq!(result.sampled_tokens[0].0, 1);
    assert_eq!(be.logits(1).unwrap(), &two_batches[..]);
}

/// A fork shares full blocks and copies the partial tail; both branches then continue apart
/// and each matches the oracle on its own token history.
#[test]
fn forked_sequences_share_blocks_and_diverge() {
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q5_0));
    let weights = Arc::new(model.open());
    let oracle = Oracle::new(&weights, KvDtype::F16);
    let mut be = backend(&weights, options(16, KvDtype::F16), SimdLevel::Scalar);
    let mut driver = Driver::new(16, POOL_SLOTS);
    let prompt = Rng::new(8).tokens(40, model.spec.vocab);
    let mut a = driver.prompt(&mut be, &prompt);
    let (mut b, copied) = driver.fork(&a);
    let (old, new) = copied.expect("40 tokens leave a partial block");
    be.copy_kv_slot(old, new).unwrap();
    assert_eq!(a.table[..2], b.table[..2]);
    assert_ne!(a.table[2], b.table[2]);

    for step in 0..12u32 {
        let (ta, tb) = (step % model.spec.vocab, (step * 7 + 3) % model.spec.vocab);
        driver.run(
            &mut be,
            &mut [
                Work {
                    seq: &mut a,
                    tokens: &[ta],
                    decode: true,
                },
                Work {
                    seq: &mut b,
                    tokens: &[tb],
                    decode: true,
                },
            ],
        );
        for (row, seq) in [&a, &b].into_iter().enumerate() {
            let diff = max_abs_diff64(be.logits(row).unwrap(), &oracle.logits(&seq.tokens));
            assert!(
                diff <= tolerance(KvDtype::F16),
                "step {step}, row {row}: {diff:e}"
            );
        }
    }
    assert_ne!(a.tokens[40..], b.tokens[40..]);
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[test]
fn neon_matches_scalar_and_the_oracle() {
    for dtype in [Dtype::F32, Dtype::Q4_K, Dtype::Q6_K] {
        let model = write_gguf(&TinySpec::for_dtype(ModelArch::Qwen25, dtype));
        prompt_and_decode(&model, 16, KvDtype::F16, SimdLevel::Neon, 20, 14);

        let weights = Arc::new(model.open());
        let prompt = Rng::new(31).tokens(35, model.spec.vocab);
        let mut logits = Vec::new();
        for level in [SimdLevel::Scalar, SimdLevel::Neon] {
            let mut be = backend(&weights, options(16, KvDtype::F32), level);
            assert_eq!(be.simd_level(), level);
            let mut driver = Driver::new(16, POOL_SLOTS);
            driver.prompt(&mut be, &prompt);
            logits.push(be.logits(0).unwrap().to_vec());
        }
        let diff = max_abs_diff(&logits[0], &logits[1]);
        assert!(diff <= 1e-4, "{dtype}: scalar and NEON differ by {diff:e}");
        // They are different code: the results are close, not identical.
        assert_ne!(logits[0], logits[1]);
    }
}

/// Two sequences through prefill batches of one and two rows, a batch of a prefill row and a
/// decode row, and decode batches of two rows. Returns the logits of every decode row and the
/// bytes of every pool slot used.
fn two_sequences(be: &mut CpuBackend, model: &TinyModel) -> (Vec<Vec<f32>>, Vec<u8>) {
    let vocab = model.spec.vocab;
    let mut rng = Rng::new(model.spec.seed + 40);
    let (first, second) = (rng.tokens(33, vocab), rng.tokens(18, vocab));
    let more = rng.tokens(9, vocab);
    let stream = rng.tokens(12, vocab);
    let mut driver = Driver::new(16, POOL_SLOTS);
    let (mut a, mut b) = (Seq::default(), Seq::default());
    let mut logits = Vec::new();
    let mut work = |be: &mut CpuBackend, a_tokens: &[u32], a_decode, b_tokens: &[u32], b_decode| {
        let mut rows = [
            Work {
                seq: &mut a,
                tokens: a_tokens,
                decode: a_decode,
            },
            Work {
                seq: &mut b,
                tokens: b_tokens,
                decode: b_decode,
            },
        ];
        driver.run(be, &mut rows);
        for row in 0..2 {
            if let Some(row_logits) = be.logits(row) {
                logits.push(row_logits.to_vec());
            }
        }
    };
    work(be, &first, false, &second[..17], false);
    work(be, &more, false, &second[17..], true);
    for pair in stream.chunks_exact(2) {
        work(be, &pair[..1], true, &pair[1..], true);
    }
    assert_eq!(logits.len(), 1 + 2 * 6);
    let pool = be.kv_pool().unwrap();
    let mut bytes = vec![0u8; pool.slot_bytes() * driver.slots_used() as usize];
    for (slot, chunk) in bytes.chunks_exact_mut(pool.slot_bytes()).enumerate() {
        pool.read(slot as u32, 0, chunk);
    }
    (logits, bytes)
}

#[test]
fn the_results_do_not_depend_on_the_number_of_threads() {
    // A vocabulary of 83 rows ends in a part of three rows; `wide` has rows of 512 columns.
    let odd = TinySpec {
        vocab: 83,
        ..TinySpec::small(ModelArch::Llama3, Dtype::F32)
    };
    let specs = [
        odd,
        TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0),
        TinySpec::wide(ModelArch::Qwen25, Dtype::Q4_K),
    ];
    for spec in &specs {
        let model = write_gguf(spec);
        let weights = Arc::new(model.open());
        for level in [SimdLevel::Scalar, SimdLevel::best()] {
            for kv in [KvDtype::F16, KvDtype::F32] {
                let mut one = backend(&weights, options(16, kv), level);
                assert_eq!(one.threads(), 1);
                let want = two_sequences(&mut one, &model);
                for threads in [2, 3, 7, 16] {
                    let mut be =
                        CpuBackend::with_threads(weights.clone(), options(16, kv), level, threads)
                            .unwrap();
                    assert_eq!(be.threads(), threads);
                    let block_bytes = be.kv_layout().block_bytes();
                    be.alloc_kv_pool(POOL_SLOTS as usize, block_bytes).unwrap();
                    // Twice on the same threads: nothing of one run is left for the next.
                    for run in 0..2 {
                        let got = two_sequences(&mut be, &model);
                        assert!(
                            got == want,
                            "{} {level:?} {kv:?}: {threads} threads differ from one (run {run})",
                            spec.dtype
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_backend_needs_a_thread_and_the_default_has_them_all() {
    let model = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::F32));
    let weights = Arc::new(model.open());
    let none = CpuBackend::with_threads(
        weights.clone(),
        options(16, KvDtype::F16),
        SimdLevel::Scalar,
        0,
    );
    let err = none.err().expect("no thread is refused");
    assert!(err.to_string().contains("at least one thread"), "{err}");
    let many = CpuBackend::with_threads(
        weights.clone(),
        options(16, KvDtype::F16),
        SimdLevel::Scalar,
        engine_backend::cpu::MAX_THREADS + 1,
    );
    let err = many.err().expect("too many threads are refused");
    assert!(err.to_string().contains("at most"), "{err}");
    let be = CpuBackend::new(weights, options(16, KvDtype::F16)).unwrap();
    assert_eq!(be.threads(), engine_backend::cpu::default_threads());
    assert!(be.threads() >= 1);
}

#[test]
fn the_default_backend_uses_the_best_kernels() {
    let model = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::F32));
    let be = CpuBackend::new(Arc::new(model.open()), options(16, KvDtype::F16)).unwrap();
    assert_eq!(be.simd_level(), SimdLevel::best());
    assert_eq!(be.name(), "cpu");
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let err = CpuBackend::with_simd(
            Arc::new(model.open()),
            options(16, KvDtype::F16),
            SimdLevel::Neon,
        )
        .err()
        .expect("NEON is not in this build");
        assert!(err.to_string().contains("neon"), "{err}");
    }
}
