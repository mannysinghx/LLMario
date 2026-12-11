//! Gate 3 for Vulkan: the Vulkan backend against the CPU reference, at every prefill and decode
//! step. The comparisons are in `tests/common/parity.rs`.
//!
//! Every test here needs a Vulkan 1.3 device, so all are `#[ignore]`d and run with
//! `cargo test -p engine-backend --test vulkan_parity -- --ignored` where there is one: Mesa's
//! software driver in the CI image, MoltenVK on a Mac (with `VORTEX_VULKAN_LOADER` naming the
//! loader). `scripts/ci-local.sh` runs both.

mod common;

use common::parity::{Device, cpu, device, options, wait_fence};
use common::*;
use engine_backend::vulkan::{VulkanBackend, VulkanKvStore};
use engine_backend::{BackendOptions, ComputeBackend, KvDtype, KvLayout, ModelWeights};
use engine_core::ModelArch;
use engine_kv::Tier0Store;
use engine_weights::Dtype;
use std::sync::Arc;

impl Device for VulkanBackend {
    const LABEL: &'static str = "Vulkan";
    const NAME: &'static str = "vulkan";
    // The pool is device memory: blocks pass through host memory on their way to NVMe.
    const TIER1_SLOTS: u32 = 4;
    type Store = VulkanKvStore;

    fn build(weights: &Arc<ModelWeights>, opts: BackendOptions) -> engine_core::Result<Self> {
        VulkanBackend::new(weights.clone(), opts)
    }

    fn layout(&self) -> KvLayout {
        *self.kv_layout()
    }

    fn store(&self) -> Option<VulkanKvStore> {
        self.kv_store()
    }

    fn describe(&self) -> String {
        format!(
            "`{}`{}, transfer queue: {:?}",
            self.device_name(),
            if self.is_software() {
                " (software)"
            } else {
                ""
            },
            self.transfer_queue()
        )
    }
}

parity_tests!(VulkanBackend, #[ignore = "needs a Vulkan device"]);

/// Blocks with recognisable contents.
fn block(slot_bytes: usize, tag: u32) -> Vec<u8> {
    (0..slot_bytes / 4)
        .flat_map(|i| (tag.wrapping_mul(0x9E37_79B9) ^ i as u32).to_le_bytes())
        .collect()
}

/// The copies the trait calls asynchronous really are: many are started before any is polled
/// (more than the pool has copy tickets, so the oldest are completed to make room), reads
/// deliver when their fence is polled, and a fence stays signalled once it has been.
#[test]
#[ignore = "needs a Vulkan device"]
fn block_copies_run_behind_fences() {
    let model = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::F32));
    let weights = Arc::new(model.open());
    let be: VulkanBackend = device(&weights, options(16, KvDtype::F16), 32);
    let mut store = be.kv_store().unwrap();
    let slot_bytes = store.slot_bytes();
    assert_eq!(store.num_slots(), 32);
    assert!(store.host_ptr(0).is_none(), "the pool is device memory");

    // 24 uploads in a row, none polled until all are started.
    let blocks: Vec<Vec<u8>> = (0..24).map(|i| block(slot_bytes, i)).collect();
    let mut fences = Vec::new();
    for (i, b) in blocks.iter().enumerate() {
        // SAFETY: each block outlives its copy (an upload reads it before it returns).
        let fence = unsafe { be.copy_kv_block_async(b.as_ptr(), i as u32, slot_bytes) };
        fences.push(fence.unwrap());
    }
    let mut ids: Vec<u64> = fences.iter().map(|f| f.0).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 24, "every copy has its own fence");
    for fence in &fences {
        wait_fence(&be, *fence);
        assert!(be.poll_fence(*fence), "a signalled fence stays signalled");
    }

    // 24 reads in a row into separate buffers, polled in reverse order.
    let mut back: Vec<Vec<u8>> = (0..24).map(|_| vec![0u8; slot_bytes]).collect();
    let mut fences = Vec::new();
    for (i, b) in back.iter_mut().enumerate() {
        // SAFETY: each buffer lives, untouched, until its fence has been waited for below.
        let fence = unsafe { be.read_kv_block_async(i as u32, b.as_mut_ptr(), slot_bytes) };
        fences.push(fence.unwrap());
    }
    for fence in fences.iter().rev() {
        wait_fence(&be, *fence);
    }
    for (i, (got, want)) in back.iter().zip(&blocks).enumerate() {
        assert!(got == want, "block {i} did not come back as it went in");
    }

    // The store's calls, which return when the copy is done, agree with the trait's.
    let mut one = vec![0u8; slot_bytes];
    store.copy(3, 30).unwrap();
    store.download(30, &mut one).unwrap();
    assert!(one == blocks[3]);
    store.upload(31, &blocks[7]).unwrap();
    store.download(31, &mut one).unwrap();
    assert!(one == blocks[7]);
    store.copy(5, 5).unwrap();
    assert!(store.upload(32, &one).is_err(), "slot out of range");
    assert!(store.download(0, &mut one[..slot_bytes - 4]).is_err());
    assert!(store.copy(0, 32).is_err());

    // A partial copy changes only its bytes.
    // SAFETY: `one` outlives the copies, which are waited for.
    unsafe {
        let fence = be.copy_kv_block_async(blocks[9].as_ptr(), 31, 64).unwrap();
        wait_fence(&be, fence);
        let fence = be
            .read_kv_block_async(31, one.as_mut_ptr(), slot_bytes)
            .unwrap();
        wait_fence(&be, fence);
    }
    assert!(one[..64] == blocks[9][..64] && one[64..] == blocks[7][64..]);
    println!("{}", be.describe());
}

/// A store outlives its backend: the pool, and the device under it, are freed when the last
/// of them goes. A read still under way when everything is dropped is not delivered late.
#[test]
#[ignore = "needs a Vulkan device"]
fn the_store_keeps_the_pool_alive() {
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0));
    let weights = Arc::new(model.open());
    let opts = options(16, KvDtype::F16);
    let mut reference = cpu(&weights, opts, 4);
    let be: VulkanBackend = device(&weights, opts, 4);
    let mut store = be.kv_store().unwrap();
    let slot_bytes = store.slot_bytes();
    let data = block(slot_bytes, 77);
    store.upload(2, &data).unwrap();
    let mut pending = vec![0u8; slot_bytes];
    // SAFETY: `pending` outlives the backend and the store, and its fence is never polled:
    // the pool waits for the copy when it is dropped and does not deliver it.
    unsafe { be.read_kv_block_async(2, pending.as_mut_ptr(), slot_bytes) }.unwrap();
    drop(be);
    let mut back = vec![0u8; slot_bytes];
    store.download(2, &mut back).unwrap();
    assert!(back == data);
    drop(store);
    // The reference is untouched by any of it.
    let mut driver = Driver::new(16, 4);
    driver.prompt(&mut reference, &[1, 2, 3]);
}

/// A context longer than Mesa 22's llvmpipe can loop over: 1,235 tokens with this model (see
/// `LoopLimit` in `src/vulkan/mod.rs`). A device either computes it as the CPU reference
/// does, or says where its limit is, computes a context of exactly that length as the
/// reference does, and refuses one token more. It never computes one wrongly.
#[test]
#[ignore = "needs a Vulkan device"]
fn a_long_context_is_right_or_refused() {
    const LONG: usize = 1400;
    const MOST: usize = 1536;
    let spec = TinySpec {
        max_positions: MOST as u32,
        ..TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)
    };
    let model = write_gguf(&spec);
    let weights = Arc::new(model.open());
    let opts = BackendOptions {
        max_batch_tokens: MOST,
        max_context: MOST,
        ..options(16, KvDtype::F16)
    };
    let slots = (MOST / 16) as u32;
    let mut reference = cpu(&weights, opts, slots);
    let mut be: VulkanBackend = device(&weights, opts, slots);
    let limit = be.context_limit();
    let length = limit.map_or(LONG, |limit| limit as usize);
    assert!(
        length >= 64,
        "{}: a limit of {length} tokens",
        be.describe()
    );

    let prompt = Rng::new(21).tokens(length, spec.vocab);
    let (mut on_cpu, mut on_device) = (Driver::new(16, slots), Driver::new(16, slots));
    on_cpu.prompt(&mut reference, &prompt);
    let mut seq = on_device.prompt(&mut be, &prompt);
    let diff = max_abs_diff(be.logits(0).unwrap(), reference.logits(0).unwrap());
    assert!(
        diff <= common::parity::LOGIT_TOLERANCE,
        "after {length} tokens the logits differ by {diff:e}"
    );
    let token = on_device.result.sampled_tokens[0].1;
    assert_eq!(token, on_cpu.result.sampled_tokens[0].1);

    match limit {
        None => println!(
            "{}: a context of {length} tokens is within {diff:e} of the CPU reference",
            be.describe()
        ),
        Some(limit) => {
            // One token more is one more than the device can loop over.
            on_device.build(&mut [Work {
                seq: &mut seq,
                tokens: &[token],
                decode: true,
            }]);
            let err = be
                .execute_batch_into(&on_device.batch, &mut on_device.result)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("ends a kernel's loops")
                    && err.contains(&format!("a context of {} tokens", limit + 1)),
                "{err}"
            );
            println!(
                "{}: a context of {limit} tokens is within {diff:e} of the CPU reference; \
                 {} tokens are refused: {err}",
                be.describe(),
                limit + 1
            );
        }
    }
}
