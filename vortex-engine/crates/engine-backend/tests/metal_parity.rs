//! Gate 3 for Metal: the Metal backend against the CPU reference, at every prefill and decode
//! step. The comparisons are in `tests/common/parity.rs`.

#![cfg(target_os = "macos")]

mod common;

use common::parity::Device;
use engine_backend::metal::MetalBackend;
use engine_backend::{BackendOptions, ComputeBackend, HostKvStore, KvLayout, ModelWeights};
use std::sync::Arc;

impl Device for MetalBackend {
    const LABEL: &'static str = "Metal";
    const NAME: &'static str = "metal";
    // Unified memory: NVMe transfers read and write the pool's slots directly.
    const TIER1_SLOTS: u32 = 0;
    type Store = HostKvStore;

    fn build(weights: &Arc<ModelWeights>, opts: BackendOptions) -> engine_core::Result<Self> {
        MetalBackend::new(weights.clone(), opts)
    }

    fn layout(&self) -> KvLayout {
        *self.kv_layout()
    }

    fn store(&self) -> Option<HostKvStore> {
        self.kv_store()
    }

    fn describe(&self) -> String {
        self.device_name().to_owned()
    }
}

parity_tests!(MetalBackend);

/// Q5_K matrices (stage 7 part A): Metal against the CPU reference, as every format the GPUs
/// share is checked (`every_weight_format_matches_the_cpu_reference`), through both the
/// small-batch and the tile kernels.
#[test]
fn q5_k_matrices_match_the_cpu_reference() {
    use common::parity::{Twin, options};
    use common::{Rng, TinySpec, write_gguf};
    use engine_backend::KvDtype;
    use engine_core::ModelArch;
    use engine_weights::Dtype;
    for arch in [ModelArch::Llama3, ModelArch::Qwen25] {
        let model = write_gguf(&TinySpec::for_dtype(arch, Dtype::Q5_K));
        for kv in [KvDtype::F32, KvDtype::F16] {
            let mut twin = Twin::<MetalBackend>::new(&model, options(16, kv), 1);
            // 41 tokens go through the tile kernels; the decode steps through the others.
            let prompt = Rng::new(model.spec.seed + 1).tokens(41, model.spec.vocab);
            twin.prompt_and_decode(0, &prompt, 14);
            assert_eq!(twin.decode_rows, 15);
            if kv == KvDtype::F32 {
                assert!(
                    twin.worst_logit <= 1e-4,
                    "{}: {:e}",
                    twin.label,
                    twin.worst_logit
                );
            }
            twin.report();
        }
    }
}

/// The attention blocks of stage 7 part B: `qwen3`'s query and key head norms and queries wider
/// than the hidden size, on Metal against the CPU. Two sequences are prefilled in one batch,
/// then decoded side by side.
#[test]
fn qwen3_head_norms_and_wide_queries_match_the_cpu_reference() {
    use common::parity::{Twin, options};
    use common::{Rng, TinySpec, write_gguf};
    use engine_backend::KvDtype;
    use engine_core::ModelArch;
    use engine_weights::Dtype;
    // The small spec's rows (64) are too short for the K formats' 256-element blocks.
    for dtype in [Dtype::F32, Dtype::Q8_0] {
        let model = write_gguf(&TinySpec::small(ModelArch::Qwen3, dtype));
        for kv in [KvDtype::F32, KvDtype::F16] {
            let mut twin = Twin::<MetalBackend>::new(&model, options(16, kv), 2);
            let mut rng = Rng::new(model.spec.seed + 3);
            let (a, b) = (
                rng.tokens(37, model.spec.vocab),
                rng.tokens(9, model.spec.vocab),
            );
            twin.step(&[(0, &a[..36], false), (1, &b[..8], false)]);
            let mut next = twin.step(&[(0, &a[36..], true), (1, &b[8..], true)]);
            for _ in 0..10 {
                let (x, y) = ([next[0]], [next[1]]);
                next = twin.step(&[(0, &x, true), (1, &y, true)]);
            }
            assert_eq!(twin.decode_rows, 22);
            if kv == KvDtype::F32 {
                assert!(
                    twin.worst_logit <= 1e-4,
                    "{}: {:e}",
                    twin.label,
                    twin.worst_logit
                );
            }
            twin.report();
        }
    }
}

/// Mixtures of experts (stage 7 part C): the tiny `qwen3moe` on Metal against the CPU, its
/// prompts through both matrix kernel families for the router and the indirect kernels for
/// the experts, three sequences side by side.
#[test]
fn qwen3moe_experts_match_the_cpu_reference() {
    use common::parity::{Twin, options};
    use common::{Rng, TinySpec, write_gguf};
    use engine_backend::KvDtype;
    use engine_core::ModelArch;
    use engine_weights::Dtype;
    for dtype in [Dtype::F32, Dtype::Q8_0] {
        let model = write_gguf(&TinySpec::small(ModelArch::Qwen3Moe, dtype));
        for kv in [KvDtype::F32, KvDtype::F16] {
            let mut twin = Twin::<MetalBackend>::new(&model, options(16, kv), 3);
            let mut rng = Rng::new(model.spec.seed + 5);
            let v = model.spec.vocab;
            let (a, b, c) = (rng.tokens(41, v), rng.tokens(12, v), rng.tokens(3, v));
            twin.step(&[
                (0, &a[..40], false),
                (1, &b[..11], false),
                (2, &c[..2], false),
            ]);
            let mut next =
                twin.step(&[(0, &a[40..], true), (1, &b[11..], true), (2, &c[2..], true)]);
            for _ in 0..8 {
                let (x, y, z) = ([next[0]], [next[1]], [next[2]]);
                next = twin.step(&[(0, &x, true), (1, &y, true), (2, &z, true)]);
            }
            assert_eq!(twin.decode_rows, 27);
            if kv == KvDtype::F32 {
                assert!(
                    twin.worst_logit <= 1e-4,
                    "{}: {:e}",
                    twin.label,
                    twin.worst_logit
                );
            }
            twin.report();
        }
    }
}

/// Token embeddings in a format Metal's matrix kernels do not read (IQ4_NL, as the real
/// Qwen4's): read on the host, they run when the output projection is a matrix of its own,
/// and match the CPU; tied to the output, which the GPU multiplies, they are refused by name.
#[test]
fn embeddings_read_on_the_host_may_be_in_any_format() {
    use common::parity::{Twin, options};
    use common::{Rng, TinySpec, write_gguf};
    use engine_backend::KvDtype;
    use engine_core::ModelArch;
    use engine_weights::Dtype;
    let spec = TinySpec {
        embed_dtype: Some(Dtype::IQ4_NL),
        ..TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)
    };
    let model = write_gguf(&spec);
    let mut twin = Twin::<MetalBackend>::new(&model, options(16, KvDtype::F32), 2);
    let mut rng = Rng::new(model.spec.seed + 3);
    let v = model.spec.vocab;
    let (a, b) = (rng.tokens(19, v), rng.tokens(4, v));
    twin.step(&[(0, &a[..18], false), (1, &b[..3], false)]);
    let mut next = twin.step(&[(0, &a[18..], true), (1, &b[3..], true)]);
    for _ in 0..4 {
        let (x, y) = ([next[0]], [next[1]]);
        next = twin.step(&[(0, &x, true), (1, &y, true)]);
    }
    assert!(
        twin.worst_logit <= 1e-4,
        "{}: {:e}",
        twin.label,
        twin.worst_logit
    );
    twin.report();

    let tied = write_gguf(&TinySpec { tied: true, ..spec });
    let weights = std::sync::Arc::new(tied.open());
    let err = MetalBackend::new(weights, options(16, KvDtype::F32))
        .err()
        .expect("refused");
    assert!(err.to_string().contains("iq4_nl"), "{err}");
}

/// Stage 8 part D1: a table read on the host lies outside every range of the file shared with
/// the GPU (macOS would wire it whole once a kernel read the range), the matrices are inside
/// them, and the results are the CPU's. Tied, the table is the output projection, and shared.
#[test]
fn a_table_read_on_the_host_is_not_shared_with_the_gpu() {
    use common::parity::{Twin, options};
    use common::{Rng, TinySpec, write_gguf};
    use engine_backend::KvDtype;
    use engine_core::ModelArch;
    use engine_weights::Dtype;
    // 8,192 rows of 64 floats: a 2 MiB table, wider than the gap matrices are joined across.
    let spec = TinySpec {
        vocab: 8192,
        embed_dtype: Some(Dtype::F32),
        ..TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)
    };
    for tied in [false, true] {
        let model = write_gguf(&TinySpec { tied, ..spec });
        let mut twin = Twin::<MetalBackend>::new(&model, options(16, KvDtype::F32), 1);
        let prompt = Rng::new(model.spec.seed + 5).tokens(20, spec.vocab);
        twin.prompt_and_decode(0, &prompt, 3);
        assert!(
            twin.worst_logit <= 1e-4,
            "{}: {:e}",
            twin.label,
            twin.worst_logit
        );
        let weights = model.open();
        let table = weights.embed();
        let (a, b) = (table.offset, table.offset + table.len_bytes());
        let ranges = twin.dev.shared_weight_ranges();
        let page = 16384;
        // Bytes of the table inside a shared range: at most the pages it shares with its
        // neighbours, untied; all of it, tied.
        let shared: usize = ranges
            .iter()
            .filter(|r| r.0 == table.part)
            .map(|&(_, s, e)| e.min(b).saturating_sub(s.max(a)))
            .sum();
        if tied {
            assert_eq!(shared, b - a, "{ranges:?}");
        } else {
            assert!(
                shared <= 2 * page,
                "{shared} bytes of the table shared: {ranges:?}"
            );
        }
        for m in weights.matrices().filter(|m| tied || *m != table) {
            let inside = ranges
                .iter()
                .any(|&(p, s, e)| p == m.part && s <= m.offset && m.offset + m.len_bytes() <= e);
            assert!(inside, "a matrix at {} is outside {ranges:?}", m.offset);
        }
        assert_eq!(
            twin.dev.shared_weight_bytes(),
            ranges.iter().map(|r| r.2 - r.1).sum::<usize>()
        );
        twin.report();
    }
}

/// A router that scores every expert the same: the tie rule alone chooses, and the earlier
/// experts must win on Metal as on the CPU.
#[test]
fn equal_router_scores_choose_the_earlier_experts() {
    use common::parity::{Twin, options};
    use common::{Rng, TinyExperts, TinySpec, write_gguf};
    use engine_backend::KvDtype;
    use engine_core::ModelArch;
    use engine_weights::Dtype;
    let small = TinySpec::small(ModelArch::Qwen3Moe, Dtype::F32);
    let spec = TinySpec {
        experts: Some(TinyExperts {
            same_router_rows: true,
            ..small.experts.unwrap()
        }),
        ..small
    };
    let model = write_gguf(&spec);
    let mut twin = Twin::<MetalBackend>::new(&model, options(16, KvDtype::F32), 3);
    let mut rng = Rng::new(model.spec.seed + 9);
    let v = model.spec.vocab;
    let (a, b) = (rng.tokens(21, v), rng.tokens(6, v));
    twin.step(&[(0, &a[..20], false), (1, &b[..5], false)]);
    let mut next = twin.step(&[(0, &a[20..], true), (1, &b[5..], true)]);
    for _ in 0..4 {
        let (x, y) = ([next[0]], [next[1]]);
        next = twin.step(&[(0, &x, true), (1, &y, true)]);
    }
    assert!(
        twin.worst_logit <= 1e-4,
        "{}: {:e}",
        twin.label,
        twin.worst_logit
    );
    twin.report();
}

/// A row with more chunks of columns than a threadgroup of the small-batch matrix kernels has
/// threads: the threads take the row's chunks in turns. With threadgroups of 1,024 threads
/// that takes a row of more than 65,536 columns, so the threadgroups are held to one SIMD
/// group here and the rows are of 2,112 columns, 33 chunks. The prompt of 41 tokens goes
/// through the tile kernels, which must give the same as before.
#[test]
fn a_row_of_more_chunks_than_a_threadgroup_has_threads() {
    use common::parity::{Twin, options};
    use common::*;
    use engine_backend::KvDtype;
    use engine_core::ModelArch;
    use engine_weights::Dtype;
    for dtype in [Dtype::F32, Dtype::Q8_0] {
        let spec = TinySpec {
            inter: 2112,
            ..TinySpec::small(ModelArch::Qwen25, dtype)
        };
        let model = write_gguf(&spec);
        let opts = options(16, KvDtype::F32);
        let mut logits: Vec<Vec<u32>> = Vec::new();
        for most_threads in [32, usize::MAX] {
            let mut twin = Twin::<MetalBackend>::with(&model, opts, 1, |weights, opts| {
                MetalBackend::with_small_threadgroups(weights.clone(), opts, most_threads).unwrap()
            });
            let prompt = Rng::new(45).tokens(41, spec.vocab);
            twin.prompt_and_decode(0, &prompt, 5);
            assert!(
                twin.worst_logit <= 1e-4,
                "{}: {:e}",
                twin.label,
                twin.worst_logit
            );
            logits.push(
                twin.dev
                    .logits(0)
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect(),
            );
            twin.report();
        }
        // The size of a threadgroup is not part of the result.
        assert!(logits[0] == logits[1], "{dtype}");
    }
}

/// The profile mode (stage 8 part A) changes the command buffers, not the kernels: the same
/// logits bit for bit, a time for every kernel the batches called, and an empty profile once
/// it is turned off.
#[test]
fn the_profile_mode_gives_the_same_bits_and_a_time_per_kernel() {
    use common::parity::{Twin, options};
    use common::*;
    use engine_backend::KvDtype;
    use engine_core::ModelArch;
    use engine_weights::Dtype;
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen3Moe, Dtype::Q8_0));
    let prompt = Rng::new(61).tokens(30, model.spec.vocab);
    let mut logits: Vec<Vec<u32>> = Vec::new();
    for profiled in [false, true] {
        let mut twin = Twin::<MetalBackend>::new(&model, options(16, KvDtype::F16), 1);
        twin.dev.set_profile(profiled);
        twin.prompt_and_decode(0, &prompt, 4);
        assert!(
            twin.worst_logit <= 1e-3,
            "{}: {:e}",
            twin.label,
            twin.worst_logit
        );
        logits.push(
            twin.dev
                .logits(0)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect(),
        );
        let profile = twin.dev.profile();
        if profiled {
            for name in [
                "fused_rmsnorm_residual",
                "moe_route",
                "moe_combine",
                "paged_attention_v2",
            ] {
                assert!(
                    profile.iter().any(|k| k.kernel == name),
                    "{name} not in {profile:?}"
                );
            }
            for k in &profile {
                assert!(k.calls > 0 && k.seconds > 0.0, "{k:?}");
            }
            // Most time first.
            assert!(profile.windows(2).all(|w| w[0].seconds >= w[1].seconds));
            twin.dev.set_profile(false);
            assert!(twin.dev.profile().is_empty());
            assert_eq!(twin.dev.gpu_seconds(), 0.0);
        } else {
            assert!(profile.is_empty(), "{profile:?}");
            assert!(twin.dev.gpu_seconds() > 0.0);
        }
    }
    assert!(
        logits[0] == logits[1],
        "the profile mode changed the logits"
    );
}

/// The MoE block's concurrent sections (stage 8) give the bits of the same calls run one after
/// another: Qwen3Moe experts at prompt lengths on both sides of the small-batch limit, and
/// Qwen4's, with a shared expert in every layer, in both tensor layouts (a 49-token batch,
/// then two-token decodes). The concurrent runs are repeated, to catch a result that depends
/// on how the GPU happens to schedule them.
#[test]
fn the_concurrent_moe_gives_the_serial_bits() {
    use common::parity::{Twin, options};
    use common::qwen4::*;
    use common::*;
    use engine_backend::{BackendOptions, ComputeBackend, KvDtype};
    use engine_core::ModelArch;
    use engine_weights::Dtype;
    const REPEATS: usize = 6;
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen3Moe, Dtype::Q8_0));
    for t in [1usize, 3, 24, 25, 40] {
        let prompt = Rng::new(70 + t as u64).tokens(t + 1, model.spec.vocab);
        let run = |concurrent: bool| {
            let mut twin = Twin::<MetalBackend>::new(&model, options(16, KvDtype::F16), 1);
            twin.dev.set_concurrency(concurrent);
            twin.prompt_and_decode(0, &prompt, 4);
            bits(twin.dev.logits(0).unwrap())
        };
        let serial = run(false);
        for repeat in 0..REPEATS {
            assert!(run(true) == serial, "Qwen3Moe, {t} tokens, repeat {repeat}");
        }
    }
    let opts = BackendOptions {
        block_tokens: 16,
        kv_dtype: KvDtype::F32,
        max_batch_tokens: 64,
        max_batch_rows: 4,
        max_context: TOP_K as usize,
        state_slots: 2,
    };
    for spec in [Qwen4Spec::joined(), Qwen4Spec::split()] {
        let weights = Arc::new(write_qwen4(&spec).open());
        let run = |concurrent: bool| {
            let mut metal = MetalBackend::new(weights.clone(), opts).unwrap();
            metal.set_concurrency(concurrent);
            let bytes = metal.kv_layout().block_bytes();
            metal.alloc_kv_pool(8, bytes).unwrap();
            bits(&fixture_engine(&mut metal))
        };
        let serial = run(false);
        for repeat in 0..REPEATS {
            assert!(run(true) == serial, "{spec:?}, repeat {repeat}");
        }
    }
}

/// Unified memory: the pool the kernels compute into is host memory the cache can address.
#[test]
fn the_pool_is_host_memory() {
    use common::*;
    use engine_core::ModelArch;
    use engine_kv::Tier0Store;
    use engine_weights::Dtype;
    let model = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::F32));
    let be: MetalBackend = parity::device(
        &Arc::new(model.open()),
        parity::options(16, engine_backend::KvDtype::F16),
        4,
    );
    assert_eq!(be.name(), "metal");
    let store = be.kv_store().unwrap();
    assert_eq!(store.host_ptr(3), Some(be.kv_pool().unwrap().slot_ptr(3)));
}

/// Qwen4's blocks on Metal (stage 7 part D): hyper-connections, the gated delta net with its
/// state slots, the n-gram embeddings, gated attention with partial rotation, and experts with
/// a shared one. Both tiny layouts (joined and split tensors) against llama.cpp's logits
/// committed in `tests/fixtures/qwen4-llamacpp.f32`, as the CPU is in `tests/qwen4.rs`, and
/// against the CPU itself.
#[test]
fn qwen4_blocks_match_the_llama_cpp_fixture_and_the_cpu() {
    use common::qwen4::*;
    use engine_backend::cpu::CpuBackend;
    use engine_backend::{BackendOptions, ComputeBackend, KvDtype};
    use std::sync::Arc;
    let bytes = std::fs::read(fixture_path()).expect("the committed fixture");
    let want: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let per_model = FIXTURE_ROWS * VOCAB as usize;
    assert_eq!(want.len(), 2 * per_model);
    let opts = BackendOptions {
        block_tokens: 16,
        kv_dtype: KvDtype::F32,
        max_batch_tokens: 64,
        max_batch_rows: 4,
        max_context: TOP_K as usize,
        state_slots: 2,
    };
    for (m, spec) in [Qwen4Spec::joined(), Qwen4Spec::split()].iter().enumerate() {
        let weights = Arc::new(write_qwen4(spec).open());
        let mut metal = MetalBackend::new(weights.clone(), opts).expect("Metal runs Qwen4");
        let bytes = metal.kv_layout().block_bytes();
        metal.alloc_kv_pool(8, bytes).unwrap();
        let got = fixture_engine(&mut metal);
        let mut cpu = CpuBackend::new(weights.clone(), opts).unwrap();
        cpu.alloc_kv_pool(8, bytes).unwrap();
        let reference = fixture_engine(&mut cpu);
        assert_eq!(got.len(), per_model);
        let worst = |other: &[f32]| {
            got.iter()
                .zip(other)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        let (vs_llama, vs_cpu) = (
            worst(&want[m * per_model..][..per_model]),
            worst(&reference),
        );
        println!(
            "Metal Qwen4 {}: largest logit difference {vs_llama:.2e} from llama.cpp, \
             {vs_cpu:.2e} from the CPU",
            if spec.joined { "joined" } else { "split" }
        );
        assert!(vs_llama <= 1e-4 && vs_cpu <= 1e-4, "{spec:?}");
    }
}
