//! The real Qwen4's log-probabilities on the CPU backend, step by step, for a prompt and the
//! tokens that followed it: what a difference from llama.cpp is investigated with (stage 5
//! part E, docs/MODEL_SUPPORT_PLAN.md). Each step prints the two most likely tokens and the
//! gap between them, as JSON, one line per step.
//!
//! Not run by default: it maps the whole model (36 GB), which needs the owner's word.
//!
//! ```text
//! VORTEX_QWEN4_MODEL=<first file of the set> VORTEX_REAL_PROMPT=<ids, comma-separated> \
//! VORTEX_REAL_FOLLOW=<ids> cargo test --release -p engine-backend --test real_logits \
//!     -- --ignored --nocapture
//! ```

mod common;

use common::{Driver, Seq};
use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::{BackendOptions, ComputeBackend, KvDtype, ModelWeights};
use std::sync::Arc;

fn ids(var: &str) -> Vec<u32> {
    std::env::var(var)
        .unwrap_or_else(|_| panic!("set {var}"))
        .split(',')
        .map(|s| s.trim().parse().expect("a token id"))
        .collect()
}

/// The two most likely tokens and their log-probabilities.
fn top_two(logits: &[f32]) -> [(u32, f64); 2] {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    let norm = max + sum.ln();
    let mut best = [(0u32, f64::NEG_INFINITY); 2];
    for (i, &l) in logits.iter().enumerate() {
        let lp = l as f64 - norm;
        if lp > best[0].1 {
            best[1] = best[0];
            best[0] = (i as u32, lp);
        } else if lp > best[1].1 {
            best[1] = (i as u32, lp);
        }
    }
    best
}

#[test]
#[ignore = "maps the real Qwen4 (36 GB): needs VORTEX_QWEN4_MODEL, VORTEX_REAL_PROMPT and VORTEX_REAL_FOLLOW"]
fn log_probabilities_of_the_real_qwen4() {
    let model = std::env::var("VORTEX_QWEN4_MODEL").expect("set VORTEX_QWEN4_MODEL");
    let prompt = ids("VORTEX_REAL_PROMPT");
    let follow = ids("VORTEX_REAL_FOLLOW");
    let weights = Arc::new(ModelWeights::open(std::path::Path::new(&model)).unwrap());
    // As `launch` runs it: half-float keys and values, one state slot.
    let opts = BackendOptions {
        block_tokens: 16,
        kv_dtype: KvDtype::F16,
        max_batch_tokens: 64,
        max_batch_rows: 4,
        max_context: 2048,
        state_slots: 1,
    };
    let mut be = CpuBackend::with_simd(weights, opts, SimdLevel::best()).unwrap();
    let bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(8, bytes).unwrap();
    let mut driver = Driver::new(16, 8);
    let mut seq = Seq {
        state_slot: Some(0),
        ..Seq::default()
    };
    driver.prompt_into(&mut be, &mut seq, &prompt);
    let mut step = 0;
    loop {
        let [a, b] = top_two(be.logits(0).unwrap());
        let next = follow.get(step).copied();
        let followed = next.map_or("null".to_owned(), |t| t.to_string());
        println!(
            "{{\"step\": {step}, \"top\": {}, \"top_logprob\": {}, \"second\": {}, \
             \"second_logprob\": {}, \"gap\": {}, \"followed\": {followed}}}",
            a.0,
            a.1,
            b.0,
            b.1,
            a.1 - b.1
        );
        let Some(next) = next else { break };
        driver.decode(&mut be, &mut seq, next);
        step += 1;
    }
}
