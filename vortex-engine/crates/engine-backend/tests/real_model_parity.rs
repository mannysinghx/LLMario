//! Metal and Vulkan against the CPU reference on a real model file. Not run by default: it
//! needs a model, and for Vulkan a device.
//!
//! ```text
//! VORTEX_TEST_MODEL=<file.gguf> cargo test --release -p engine-backend \
//!     --test real_model_parity -- --ignored --nocapture [metal|vulkan]
//! ```
//!
//! Every logit of every decode step is compared, for both key/value element types. With `f32`
//! storage the backends must agree within the gate's `1e-3`. With half floats the test reports
//! the difference and holds it to `2e-2`: a value that lands on the other side of a rounding
//! boundary on one backend is stored one half-float step away, and through the 24 or more
//! layers of a real model those steps add up to more than the synthetic two-layer models show.

mod common;

use common::*;
use engine_backend::cpu::CpuBackend;
use engine_backend::{BackendOptions, ComputeBackend, KvDtype, ModelWeights};
use std::path::PathBuf;
use std::sync::Arc;

type Build = fn(Arc<ModelWeights>, BackendOptions) -> engine_core::Result<Box<dyn ComputeBackend>>;

#[cfg(target_os = "macos")]
#[test]
#[ignore = "needs VORTEX_TEST_MODEL=<model file>"]
fn metal_matches_the_cpu_reference_on_a_real_model() {
    compare("Metal", |weights, opts| {
        let be = engine_backend::metal::MetalBackend::new(weights, opts)?;
        println!("Metal on `{}`", be.device_name());
        Ok(Box::new(be))
    });
}

#[test]
#[ignore = "needs VORTEX_TEST_MODEL=<model file> and a Vulkan device"]
fn vulkan_matches_the_cpu_reference_on_a_real_model() {
    compare("Vulkan", |weights, opts| {
        let be = engine_backend::vulkan::VulkanBackend::new(weights, opts)?;
        println!(
            "Vulkan on `{}`, transfer queue {:?}",
            be.device_name(),
            be.transfer_queue()
        );
        Ok(Box::new(be))
    });
}

fn compare(label: &str, build: Build) {
    let path = PathBuf::from(
        std::env::var("VORTEX_TEST_MODEL").expect("set VORTEX_TEST_MODEL to a model file"),
    );
    let weights = Arc::new(ModelWeights::open(&path).unwrap());
    let vocab = weights.config().vocab_size;
    println!("{}: {:?}", file_name(&path), weights.config());
    let prompt = Rng::new(2026).tokens(40, vocab.min(30_000));
    const STEPS: usize = 12;

    for (kv, tolerance) in [(KvDtype::F32, 1e-3f32), (KvDtype::F16, 2e-2)] {
        let opts = BackendOptions {
            block_tokens: 16,
            kv_dtype: kv,
            max_batch_tokens: 64,
            max_batch_rows: 1,
            max_context: 64,
            state_slots: 0,
        };
        let mut reference = CpuBackend::new(weights.clone(), opts).unwrap();
        let mut device = build(weights.clone(), opts).unwrap();
        let block_bytes = reference.kv_layout().block_bytes();
        reference.alloc_kv_pool(4, block_bytes).unwrap();
        device.alloc_kv_pool(4, block_bytes).unwrap();
        let (mut driver_c, mut driver_m) = (Driver::new(16, 4), Driver::new(16, 4));
        let mut seq_c = driver_c.prompt(&mut reference, &prompt);
        let mut seq_m = driver_m.prompt(device.as_mut(), &prompt);
        let (mut worst, mut same_tokens, mut span) = (0.0f32, 0, 0.0f32);
        for step in 0..=STEPS {
            let row = driver_c.batch.num_rows() - 1;
            let (want, got) = (reference.logits(row).unwrap(), device.logits(row).unwrap());
            let diff = max_abs_diff(got, want);
            assert!(
                diff <= tolerance,
                "{label}, {kv:?} step {step}: logits differ by {diff:e}"
            );
            worst = worst.max(diff);
            let (lo, hi) = want
                .iter()
                .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
            span = span.max(hi - lo);
            let (token_c, token_m) = (
                driver_c.result.sampled_tokens[0].1,
                driver_m.result.sampled_tokens[0].1,
            );
            same_tokens += usize::from(token_c == token_m);
            if step < STEPS {
                // Both continue with the reference's token.
                driver_c.decode(&mut reference, &mut seq_c, token_c);
                driver_m.decode(device.as_mut(), &mut seq_m, token_c);
            }
        }
        println!(
            "{label}, {kv:?} keys and values: largest logit difference {worst:.2e} over {} steps \
             (logits span {span:.1}); same token chosen at {same_tokens} of {} steps",
            STEPS + 1,
            STEPS + 1
        );
    }
}
