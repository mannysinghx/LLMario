//! Everything the backend must refuse, and how it says so (invariant 5: no silent fallbacks).

mod common;

use common::*;
use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::{BackendOptions, ComputeBackend, KvDtype, ModelWeights};
use engine_core::{EngineError, ModelArch};
use engine_proto::{ExecutionBatch, ExecutionResult};
use engine_weights::Dtype;
use std::sync::Arc;

fn small() -> TinySpec {
    TinySpec::small(ModelArch::Llama3, Dtype::F32)
}

fn open_error(spec: &TinySpec, extras: GgufExtras) -> String {
    let model = write_gguf_with(spec, &extras);
    ModelWeights::open(&model.path).unwrap_err().to_string()
}

#[test]
fn models_the_backends_cannot_run_are_refused_by_name() {
    // A matrix in a format the engine does not decode.
    let wide = TinySpec::wide(ModelArch::Llama3, Dtype::Q4_K);
    let text = open_error(
        &wide,
        GgufExtras {
            retype: vec![("blk.1.ffn_up.weight".into(), Dtype::IQ4_XS)],
            ..GgufExtras::default()
        },
    );
    assert!(
        text.contains("blk.1.ffn_up.weight") && text.contains("iq4_xs"),
        "{text}"
    );

    // A missing tensor.
    let text = open_error(
        &small(),
        GgufExtras {
            omit: vec!["blk.0.ffn_down.weight".into()],
            ..GgufExtras::default()
        },
    );
    assert!(
        text.contains("`blk.0.ffn_down.weight` is missing"),
        "{text}"
    );

    // A tensor of the wrong shape.
    let text = open_error(
        &small(),
        GgufExtras {
            omit: vec!["output_norm.weight".into()],
            tensors: vec![("output_norm.weight".into(), vec![65])],
            ..GgufExtras::default()
        },
    );
    assert!(
        text.contains("output_norm.weight") && text.contains("[65]") && text.contains("[64]"),
        "{text}"
    );

    // Rotary variants that are not implemented.
    let text = open_error(
        &small(),
        GgufExtras {
            tensors: vec![("rope_freqs.weight".into(), vec![8])],
            ..GgufExtras::default()
        },
    );
    assert!(text.contains("rope_freqs.weight"), "{text}");
    let text = open_error(
        &small(),
        GgufExtras {
            string_meta: vec![("llama.rope.scaling.type".into(), "linear".into())],
            ..GgufExtras::default()
        },
    );
    assert!(
        text.contains("llama.rope.scaling.type") && text.contains("linear"),
        "{text}"
    );
    let text = open_error(
        &small(),
        GgufExtras {
            u32_meta: vec![("llama.rope.dimension_count".into(), 8)],
            ..GgufExtras::default()
        },
    );
    assert!(text.contains("llama.rope.dimension_count"), "{text}");

    // The same keys with the values the forward pass implements are accepted.
    let model = write_gguf_with(
        &small(),
        &GgufExtras {
            string_meta: vec![("llama.rope.scaling.type".into(), "none".into())],
            u32_meta: vec![("llama.rope.dimension_count".into(), 16)],
            ..GgufExtras::default()
        },
    );
    assert!(ModelWeights::open(&model.path).is_ok());

    // Not a model file at all.
    let err = ModelWeights::open(std::path::Path::new("/nonexistent/model.bin")).unwrap_err();
    assert!(matches!(err, EngineError::Unsupported(_)), "{err}");
    // A safetensors file without its config.json.
    let model = write_safetensors(&small());
    std::fs::remove_file(model.path.with_file_name("config.json")).unwrap();
    let err = ModelWeights::open(&model.path).unwrap_err();
    assert!(err.to_string().contains("config.json"), "{err}");
}

fn options() -> BackendOptions {
    BackendOptions {
        block_tokens: 16,
        kv_dtype: KvDtype::F16,
        max_batch_tokens: 8,
        max_batch_rows: 2,
        max_context: 40,
        state_slots: 0,
    }
}

fn batch(rows: &[(u32, &[u32], &[u32], bool)]) -> ExecutionBatch {
    let mut batch = ExecutionBatch::with_capacity(64, 8, 64);
    for &(first, tokens, table, decode) in rows {
        let slots: Vec<u32> = (first..first + tokens.len() as u32)
            .map(|p| table[(p / 16) as usize] * 16 + p % 16)
            .collect();
        batch
            .push_row(first, tokens, &slots, table, decode)
            .unwrap();
    }
    batch
}

#[test]
fn qwen3_tensors_are_checked_by_name() {
    let moe = TinySpec::small(ModelArch::Qwen3Moe, Dtype::F32);
    // A missing expert tensor, a missing router and a missing head norm.
    for name in [
        "blk.1.ffn_down_exps.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.1.attn_k_norm.weight",
    ] {
        let text = open_error(
            &moe,
            GgufExtras {
                omit: vec![name.into()],
                ..GgufExtras::default()
            },
        );
        assert!(text.contains(name) && text.contains("missing"), "{text}");
    }
    // An expert tensor of the wrong shape (one expert too few).
    let text = open_error(
        &moe,
        GgufExtras {
            omit: vec!["blk.0.ffn_up_exps.weight".into()],
            tensors: vec![("blk.0.ffn_up_exps.weight".into(), vec![5, 32, 64])],
            ..GgufExtras::default()
        },
    );
    assert!(
        text.contains("blk.0.ffn_up_exps.weight") && text.contains("[6, 32, 64]"),
        "{text}"
    );
}

/// Metal and Vulkan do not run Qwen 3's blocks yet, and say which and why rather than
/// computing something else.
#[test]
fn gpu_backends_refuse_qwen3_blocks_by_name() {
    let opts = options();
    for (arch, what) in [
        (ModelArch::Qwen3, "query heads whose total width"),
        (ModelArch::Qwen3Moe, "query heads whose total width"),
    ] {
        let model = write_gguf(&TinySpec::small(arch, Dtype::F32));
        let weights = Arc::new(model.open());
        assert_eq!(weights.cpu_only().map(|w| &w[..what.len()]), Some(what));
        #[cfg(target_os = "macos")]
        {
            let err = engine_backend::metal::MetalBackend::new(weights.clone(), opts)
                .err()
                .expect("Metal refuses");
            assert!(
                err.to_string().contains(what) && err.to_string().contains("stage 7"),
                "{err}"
            );
        }
        if std::env::var_os("VORTEX_VULKAN_LOADER").is_some() || cfg!(target_os = "linux") {
            let err = engine_backend::vulkan::VulkanBackend::new(weights.clone(), opts)
                .err()
                .expect("Vulkan refuses");
            assert!(err.to_string().contains(what), "{err}");
        }
        // The CPU runs them.
        assert!(CpuBackend::with_simd(weights, opts, SimdLevel::Scalar).is_ok());
    }
    // With heads as wide as the hidden size over the head count, the head norms are named.
    for arch in [ModelArch::Qwen3, ModelArch::Qwen3Moe] {
        let spec = TinySpec {
            head_width: Some(16),
            ..TinySpec::small(arch, Dtype::F32)
        };
        let weights = write_gguf(&spec).open();
        assert_eq!(weights.cpu_only(), Some("query and key head norms"));
    }
}

#[test]
fn backends_refuse_what_they_were_not_built_for() {
    let model = write_gguf(&small());
    let weights = Arc::new(model.open());
    let new =
        |opts: BackendOptions| CpuBackend::with_simd(weights.clone(), opts, SimdLevel::Scalar);

    // Options the model cannot serve.
    for bad in [
        BackendOptions {
            block_tokens: 24,
            ..options()
        },
        BackendOptions {
            max_context: 257,
            ..options()
        },
        BackendOptions {
            max_batch_tokens: 0,
            ..options()
        },
    ] {
        assert!(matches!(new(bad).err(), Some(EngineError::Config(_))));
    }

    let mut be = new(options()).unwrap();
    let mut out = ExecutionResult::with_capacity(4);
    let one = batch(&[(0, &[1], &[0], true)]);
    // No pool yet.
    let err = be.execute_batch_into(&one, &mut out).unwrap_err();
    assert!(
        err.to_string().contains("KV pool has not been allocated"),
        "{err}"
    );
    assert!(be.kv_store().is_none());
    assert!(be.copy_kv_slot(0, 1).is_err());

    // The pool must be the model's.
    let block_bytes = be.kv_layout().block_bytes();
    assert!(be.alloc_kv_pool(4, block_bytes + 2).is_err());
    assert!(be.alloc_kv_pool(4, block_bytes).is_ok());
    assert!(
        be.alloc_kv_pool(4, block_bytes).is_err(),
        "one pool per backend"
    );

    let mut refused = |b: &ExecutionBatch, needle: &str| {
        let err = be.execute_batch_into(b, &mut out).unwrap_err();
        assert!(matches!(err, EngineError::Protocol(_)), "{err}");
        assert!(
            err.to_string().contains(needle),
            "`{needle}` not in `{err}`"
        );
        assert!(out.sampled_tokens.is_empty());
        assert!(be.logits(0).is_none(), "a refused batch leaves no logits");
    };
    refused(&batch(&[(0, &[80], &[0], true)]), "token id 80");
    refused(&batch(&[(0, &[1], &[4], true)]), "slot 4");
    refused(&batch(&[(0, &[1; 9], &[0], false)]), "9 tokens");
    refused(
        &batch(&[
            (0, &[1], &[0], true),
            (0, &[2], &[1], true),
            (0, &[3], &[2], true),
        ]),
        "3 rows",
    );
    refused(
        &batch(&[(40, &[1], &[0, 1, 2], true)]),
        "sequence of 41 tokens",
    );
    // A batch that breaks the protocol itself (a slot that is not the position's).
    let mut broken = batch(&[(0, &[1, 2], &[0], false)]);
    broken.slot_mapping[1] = 7;
    refused(&broken, "execution batch");

    // After all that, a good batch still runs.
    be.execute_batch_into(&one, &mut out).unwrap();
    assert_eq!(out.sampled_tokens.len(), 1);
    assert!(be.logits(0).is_some());
}

/// A NaN in the weights reaches the logits; the backend reports it instead of choosing a token.
#[test]
fn nan_logits_are_an_error() {
    let model = write_gguf(&small());
    let offset = model.open().output().offset;
    let mut bytes = std::fs::read(&model.path).unwrap();
    bytes[offset + 4 * 5..offset + 4 * 6].copy_from_slice(&f32::NAN.to_le_bytes());
    std::fs::write(&model.path, bytes).unwrap();

    let mut be =
        CpuBackend::with_simd(Arc::new(model.open()), options(), SimdLevel::Scalar).unwrap();
    let block_bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(2, block_bytes).unwrap();
    let err = be
        .execute_batch(&batch(&[(0, &[3], &[0], true)]))
        .unwrap_err();
    assert!(err.to_string().contains("logit 0 is NaN"), "{err}");
}

/// A split GGUF set is read by `engine-weights`, but every backend addresses a matrix as an
/// offset into one mapped file, so the loader refuses the set by name instead of reading
/// weights from the wrong file.
#[test]
fn a_split_set_is_refused_by_the_loader() {
    let plain = write_gguf_with(&small(), &GgufExtras::default());
    let tensors = engine_weights::GgufFile::open(&plain.path)
        .unwrap()
        .entries()
        .len() as u32;
    // Every tensor in the first part; the second part holds none.
    let first_part = write_gguf_with(
        &small(),
        &GgufExtras {
            u32_meta: vec![
                ("split.no".into(), 0),
                ("split.count".into(), 2),
                ("split.tensors.count".into(), tensors),
            ],
            ..GgufExtras::default()
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("Tiny-00001-of-00002.gguf");
    std::fs::copy(&first_part.path, &first).unwrap();
    let mut second = b"GGUF".to_vec();
    second.extend_from_slice(&3u32.to_le_bytes());
    second.extend_from_slice(&0u64.to_le_bytes());
    second.extend_from_slice(&2u64.to_le_bytes());
    for (key, value) in [("split.no", 1u32), ("split.count", 2)] {
        second.extend_from_slice(&(key.len() as u64).to_le_bytes());
        second.extend_from_slice(key.as_bytes());
        second.extend_from_slice(&4u32.to_le_bytes());
        second.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(dir.path().join("Tiny-00002-of-00002.gguf"), second).unwrap();

    // The reader opens the set...
    assert_eq!(
        engine_weights::GgufFile::open(&first).unwrap().part_count(),
        2
    );
    // ...and the loader refuses it.
    let text = ModelWeights::open(&first).unwrap_err().to_string();
    assert!(
        text.contains("split GGUF set of 2 files") && text.contains("do not run split sets"),
        "{text}"
    );
}

/// Q5_K and IQ4_NL matrices: the CPU runs them, and the GPU backends refuse them by name when
/// they are built, not at the first batch (stage 7 of docs/MODEL_SUPPORT_PLAN.md).
#[test]
fn cpu_only_formats_run_on_the_cpu_and_the_gpus_name_them() {
    for dtype in [Dtype::Q5_K, Dtype::IQ4_NL] {
        let model = write_gguf(&TinySpec::for_dtype(ModelArch::Qwen25, dtype));
        let weights = Arc::new(model.open());
        assert!(CpuBackend::with_simd(weights.clone(), options(), SimdLevel::Scalar).is_ok());
        let name = dtype.to_string();
        #[cfg(target_os = "macos")]
        {
            let err = engine_backend::metal::MetalBackend::new(weights.clone(), options())
                .err()
                .expect("Metal refuses");
            assert!(err.to_string().contains(&name), "{err}");
        }
        if std::env::var_os("VORTEX_VULKAN_LOADER").is_some() || cfg!(target_os = "linux") {
            let err = engine_backend::vulkan::VulkanBackend::new(weights.clone(), options())
                .err()
                .expect("Vulkan refuses");
            assert!(err.to_string().contains(&name), "{err}");
        }
        let _ = &name;
    }
}
