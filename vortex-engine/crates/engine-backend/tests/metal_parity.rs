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
