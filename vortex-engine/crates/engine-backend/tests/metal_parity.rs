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
