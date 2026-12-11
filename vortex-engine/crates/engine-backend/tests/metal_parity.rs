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

/// Contexts long enough for the attention kernel to cut them into several segments: a prompt
/// fed in one batch, decode steps over it, and a batch whose rows have a long and a short
/// context, where the short one's later segments are empty. Heads of 16 dimensions (half the
/// kernel's threads own none) and of 64 (each owns two), half-float and float pools, blocks of
/// 16 and 32 tokens. With room for 1,024 tokens a batch, the buffer of partial results holds
/// every segment of the prompt's 602 tokens; with room for 608 it does not, and the kernels
/// are called twice a layer, the second time from a token that is not the batch's first.
#[test]
fn long_contexts_are_attended_in_segments() {
    use common::parity::{Twin, options};
    use common::*;
    use engine_backend::KvDtype;
    use engine_core::ModelArch;
    use engine_weights::Dtype;
    const MOST: usize = 1024;
    let small = TinySpec {
        max_positions: MOST as u32,
        ..TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)
    };
    let wide_heads = TinySpec {
        hidden: 256,
        inter: 512,
        heads: 4,
        kv_heads: 2,
        vocab: 48,
        ..small.clone()
    };
    for (spec, block_tokens, kv_dtype, max_batch_tokens) in [
        (small.clone(), 16, KvDtype::F16, MOST),
        (small, 32, KvDtype::F32, 608),
        (wide_heads.clone(), 32, KvDtype::F16, 608),
        (wide_heads, 16, KvDtype::F32, MOST),
    ] {
        let model = write_gguf(&spec);
        let opts = BackendOptions {
            max_batch_tokens,
            max_context: MOST,
            ..options(block_tokens, kv_dtype)
        };
        let mut twin = Twin::<MetalBackend>::new(&model, opts, 2);
        let mut rng = Rng::new(57);
        // 601 tokens in one batch, then decode steps one token at a time.
        let long = rng.tokens(602, spec.vocab);
        twin.prompt_and_decode(0, &long, 3);
        // A second, short sequence; then both decode in one batch.
        let short = rng.tokens(21, spec.vocab);
        twin.step(&[(1, &short[..20], false)]);
        let mut next = twin.step(&[(0, &long[..1], true), (1, &short[20..], true)]);
        for _ in 0..3 {
            next = twin.step(&[(0, &next[..1], true), (1, &next[1..], true)]);
        }
        // A second long stretch for the short sequence, while the long one decodes.
        let more = rng.tokens(300, spec.vocab);
        twin.step(&[(1, &more, false), (0, &next[..1], true)]);
        assert_eq!(twin.cpu_seqs[0].tokens.len(), 602 + 3 + 4 + 1);
        assert_eq!(twin.cpu_seqs[1].tokens.len(), 21 + 3 + 300);
        twin.report();
    }
}
