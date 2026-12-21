//! The real Qwen4's log-probabilities on the CPU backend, step by step, for a prompt and the
//! tokens that followed it: what a difference from llama.cpp is investigated with (stage 5
//! part E, docs/MODEL_SUPPORT_PLAN.md). Each step prints the two most likely tokens and the
//! gap between them, as JSON, one line per step.
//!
//! Not run by default: it maps the whole model (36 GB), which needs the owner's word.
//!
//! Either list of ids may be `@<file>`, a file of comma-separated ids (a long prompt).
//! `VORTEX_REAL_DENSE=1` turns sparse attention off (`CpuBackend::with_dense_attention`).
//! `VORTEX_REAL_BACKEND=metal` runs it on Metal (stage 7 part E; default `cpu`).
//! `VORTEX_REAL_REPEATS=N` repeats prefill without unloading or reusing a prefix.
//! `VORTEX_REAL_SPLIT_ABBA=1` warms each Q8 path once, then alternates their
//! order in pairs on one backend. Use 2 + 4n repeats with profiling off.
//! `VORTEX_REAL_GROUPED=1` enables Stage 8B grouped expert prefill on Metal.
//! `VORTEX_REAL_CONCURRENCY=0` runs the MoE block's calls one after another on Metal (stage 8;
//! the same bits, for timing the overlap against its absence on one build).
//! `VORTEX_REAL_ADVICE=0` stops hinting each batch's embedding and n-gram rows to the OS
//! before they are read; `alt` hints every other batch and prints each batch's wall time,
//! with whether it was hinted, as JSON lines on stderr (stage 8,
//! docs/STAGE8_ROW_ADVICE_DESIGN.md; the same bits either way).
//!
//! ```text
//! VORTEX_QWEN4_MODEL=<first file of the set> VORTEX_REAL_PROMPT=<ids, comma-separated> \
//! VORTEX_REAL_FOLLOW=<ids> [VORTEX_REAL_CONTEXT=<tokens, default 2048>] \
//!     cargo test --release -p engine-backend --test real_logits \
//!     -- --ignored --nocapture
//! ```

mod common;

use common::{Driver, Seq};
use engine_backend::cpu::{CpuBackend, SimdLevel, default_threads};
use engine_backend::{BackendOptions, ComputeBackend, KvDtype, ModelWeights, RowAdviceStats};
use std::sync::Arc;

/// Token ids from `var`, or from the file it names when it starts with `@`.
fn ids(var: &str) -> Vec<u32> {
    let value = std::env::var(var).unwrap_or_else(|_| panic!("set {var}"));
    let value = match value.strip_prefix('@') {
        Some(file) => std::fs::read_to_string(file).expect("read the ids file"),
        None => value,
    };
    value
        .split(',')
        .map(|s| s.trim().parse().expect("a token id"))
        .collect()
}

/// The two most likely tokens and their log-probabilities.
/// The CPU backend, or Metal's: what is read from it besides the trait is the sparse choices.
/// One of them lives for the whole test, so the difference in size does not matter.
#[allow(clippy::large_enum_variant)]
enum Backend {
    Cpu(CpuBackend),
    #[cfg(target_os = "macos")]
    Metal(engine_backend::metal::MetalBackend),
}

impl Backend {
    fn new(metal: bool, dense: bool, weights: Arc<ModelWeights>, opts: BackendOptions) -> Backend {
        if metal {
            #[cfg(target_os = "macos")]
            return Backend::Metal(
                engine_backend::metal::MetalBackend::with_weight_residency(
                    weights,
                    opts,
                    std::env::var("VORTEX_RESIDENT_WEIGHTS").is_ok_and(|v| v == "1"),
                )
                .unwrap(),
            );
            #[cfg(not(target_os = "macos"))]
            panic!("Metal is macOS's");
        }
        if dense {
            eprintln!("dense attention by request");
            let threads = default_threads();
            return Backend::Cpu(
                CpuBackend::with_dense_attention(weights, opts, SimdLevel::best(), threads)
                    .unwrap(),
            );
        }
        Backend::Cpu(CpuBackend::new(weights, opts).unwrap())
    }

    fn as_dyn(&mut self) -> &mut dyn ComputeBackend {
        match self {
            Backend::Cpu(b) => b,
            #[cfg(target_os = "macos")]
            Backend::Metal(b) => b,
        }
    }

    fn block_bytes(&self) -> usize {
        match self {
            Backend::Cpu(b) => b.kv_layout().block_bytes(),
            #[cfg(target_os = "macos")]
            Backend::Metal(b) => b.kv_layout().block_bytes(),
        }
    }

    /// The profile mode (stage 8 part A; Metal only).
    fn set_profile(&mut self, on: bool) {
        match self {
            Backend::Cpu(_) => assert!(!on, "the profile mode is Metal's"),
            #[cfg(target_os = "macos")]
            Backend::Metal(b) => b.set_profile(on),
        }
    }

    /// Whether the MoE block's independent calls run together (stage 8; Metal only).
    fn set_concurrency(&mut self, on: bool) {
        match self {
            Backend::Cpu(_) => assert!(on, "the concurrent sections are Metal's"),
            #[cfg(target_os = "macos")]
            Backend::Metal(b) => b.set_concurrency(on),
        }
    }

    /// Whether each batch's table rows are hinted to the OS before they are read.
    fn set_row_advice(&mut self, on: bool) {
        match self {
            Backend::Cpu(b) => b.set_row_advice(on),
            #[cfg(target_os = "macos")]
            Backend::Metal(b) => b.set_row_advice(on),
        }
    }

    fn row_advice(&self) -> RowAdviceStats {
        match self {
            Backend::Cpu(b) => b.row_advice(),
            #[cfg(target_os = "macos")]
            Backend::Metal(b) => b.row_advice(),
        }
    }

    /// Prints the GPU time of the batches since the profile was last set, and the profile, as
    /// JSON lines on stderr; then clears them. Nothing on the CPU.
    fn report(&mut self, label: &str, profiled: bool) {
        match self {
            // Both are used only by the Metal arm, which exists only on macOS.
            Backend::Cpu(_) => {
                let _ = (label, profiled);
            }
            #[cfg(target_os = "macos")]
            Backend::Metal(b) => {
                eprintln!("{{\"{label}_gpu_seconds\": {}}}", b.gpu_seconds());
                for k in b.profile() {
                    eprintln!(
                        "{{\"phase\": \"{label}\", \"kernel\": \"{}\", \"calls\": {}, \"seconds\": {}}}",
                        k.kernel, k.calls, k.seconds
                    );
                }
                b.set_profile(profiled);
            }
        }
    }

    fn sparse_choices(&self) -> (u64, u64) {
        match self {
            Backend::Cpu(b) => b.sparse_choices(),
            #[cfg(target_os = "macos")]
            Backend::Metal(b) => b.sparse_choices(),
        }
    }
}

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
    let setup = std::time::Instant::now();
    let weights = Arc::new(ModelWeights::open(std::path::Path::new(&model)).unwrap());
    // A model with no recurrent state (Qwen2.5, for the profile of stage 8 part A) takes no
    // state slot.
    let recurrent = weights.config().qwen4.is_some();
    // Past 2,048 tokens attention is sparse (stage 6): VORTEX_REAL_CONTEXT raises the limit.
    let context: usize = std::env::var("VORTEX_REAL_CONTEXT").map_or(2048, |c| c.parse().unwrap());
    assert!(
        prompt.len() + follow.len() <= context,
        "raise VORTEX_REAL_CONTEXT"
    );
    // VORTEX_REAL_CHUNK: prompt tokens per batch (default 256; the server's chunk is 512).
    let chunk: usize = std::env::var("VORTEX_REAL_CHUNK").map_or(256, |c| c.parse().unwrap());
    // As `launch` runs it: half-float keys and values, one state slot (none for a model
    // without recurrent state, which the slot book refuses one for).
    let opts = BackendOptions {
        block_tokens: 16,
        kv_dtype: KvDtype::F16,
        max_batch_tokens: chunk,
        max_batch_rows: 4,
        max_context: context,
        state_slots: usize::from(recurrent),
    };
    // Every thread, as `launch` gives it (threads change no bit: tests/qwen4.rs).
    // VORTEX_REAL_DENSE=1: every attention layer attends to every position (a check of how
    // much a difference owes to the positions sparse attention chose).
    let metal = std::env::var("VORTEX_REAL_BACKEND").is_ok_and(|v| v == "metal");
    let dense = std::env::var("VORTEX_REAL_DENSE").is_ok_and(|v| v == "1");
    assert!(!(metal && dense), "dense attention by request is the CPU's");
    let mut be = Backend::new(metal, dense, weights, opts);
    #[cfg(target_os = "macos")]
    if let Backend::Metal(b) = &mut be {
        let enabled = |key| std::env::var(key).is_ok_and(|v| v == "1");
        let grouped = enabled("VORTEX_REAL_GROUPED");
        let delta = enabled("VORTEX_SIMD_DELTA");
        let q8 = enabled("VORTEX_SIMD_Q8");
        b.set_grouped_experts(grouped);
        b.set_simd_prefill(delta, q8);
        let wide = enabled("VORTEX_WIDE_Q8");
        let adaptive = enabled("VORTEX_ADAPTIVE_MOE");
        b.set_prefill_tiles(wide, adaptive);
        let fused = enabled("VORTEX_FUSED_MOE");
        eprintln!(
            "Metal residency requested={}",
            b.weight_residency_requested()
        );
        b.set_host_timing(enabled("VORTEX_HOST_TIMING"));
        let large = enabled("VORTEX_LARGE_Q8");
        b.set_large_q8(large);
        let split = enabled("VORTEX_SPLIT_Q8");
        b.set_split_q8(split);
        eprintln!("Metal split Q8 enabled={split}");
        let rows = enabled("VORTEX_DELTA_ROWS");
        b.set_delta_rows(rows);
        eprintln!("Metal delta rows enabled={rows}");
        eprintln!("Metal large Q8 enabled={large}");
        let paired = enabled("VORTEX_PAIRED_GATE");
        b.set_paired_gate(paired);
        eprintln!("Metal paired gate enabled={paired}");
        let narrow = enabled("VORTEX_NARROW_Q8");
        b.set_narrow_q8(narrow);
        eprintln!("Metal narrow Q8 enabled={narrow}");
        let attention = enabled("VORTEX_TOKEN_MAJOR_ATTENTION");
        b.set_token_major_attention(attention);
        eprintln!("Metal token-major attention enabled={attention}");
        b.set_fused_experts(fused);
        eprintln!("Metal fusion enabled={fused}");
        eprintln!("Metal tiles wide={wide} adaptive={adaptive}");
        eprintln!("Metal prefill grouped={grouped} delta={delta} q8={q8}");
    }
    let bytes = be.block_bytes();
    let blocks = context.div_ceil(16) as u32 + 2;
    be.as_dyn().alloc_kv_pool(blocks as usize, bytes).unwrap();
    // VORTEX_REAL_PROFILE=1 (Metal): GPU time by kernel, for the prompt and for the steps
    // after it, as JSON lines on stderr. Each kernel call then waits for the GPU, so the
    // times printed beside it are not the engine's speed.
    let profiled = std::env::var("VORTEX_REAL_PROFILE").is_ok_and(|v| v == "1");
    let repeats = std::env::var("VORTEX_REAL_REPEATS").map_or(1, |v| v.parse::<usize>().unwrap());
    assert!(repeats > 0);
    let paired = std::env::var("VORTEX_REAL_SPLIT_ABBA").is_ok_and(|v| v == "1");
    if paired {
        assert!(metal && !profiled && repeats >= 6 && repeats % 4 == 2);
    }
    let concurrent = std::env::var("VORTEX_REAL_CONCURRENCY").map_or(true, |v| v != "0");
    be.set_concurrency(concurrent);
    eprintln!("MoE overlap {}", if concurrent { "on" } else { "off" });
    // VORTEX_REAL_ADVICE: 1 (default), 0, or alt (every other batch, each one timed).
    let advice = std::env::var("VORTEX_REAL_ADVICE").unwrap_or_else(|_| "1".to_owned());
    assert!(
        ["0", "1", "alt"].contains(&advice.as_str()),
        "VORTEX_REAL_ADVICE is 0, 1 or alt"
    );
    let alternate = advice == "alt";
    be.set_row_advice(advice != "0");
    eprintln!("row hints {advice}");
    // Before batch `n`: in `alt`, hints on even batches; returns whether they are on.
    let mut batches = 0usize;
    let mut before = |be: &mut Backend| {
        let on = batches % 2 == 0;
        batches += 1;
        if alternate {
            be.set_row_advice(on);
        }
        on
    };
    let timed = |phase: &str, n: usize, on: bool, since: std::time::Instant| {
        if alternate {
            eprintln!(
                "{{\"phase\": \"{phase}\", \"batch\": {n}, \"hinted\": {on}, \"us\": {}}}",
                since.elapsed().as_micros()
            );
        }
    };
    eprintln!("setup seconds {:.6}", setup.elapsed().as_secs_f64());
    // Reuse the backend and allocations only. Position zero resets the
    // recurrent slot and a new driver exposes no previous KV blocks.
    for run in 0..repeats {
        // One warmup per path, followed by AB then BA in each block.
        #[cfg(target_os = "macos")]
        if paired && let Backend::Metal(b) = &mut be {
            let split = run == 1 || (run >= 2 && matches!((run - 2) % 4, 1 | 2));
            b.set_split_q8(split);
            eprintln!("paired run={run} split={split}");
        }
        let last = run + 1 == repeats;
        be.set_profile(profiled && last);
        let mut driver = Driver::new(16, blocks);
        let mut seq = Seq {
            state_slot: recurrent.then_some(0),
            ..Seq::default()
        };
        let started = std::time::Instant::now();
        for (n, part) in prompt.chunks(chunk).enumerate() {
            let on = before(&mut be);
            let t0 = std::time::Instant::now();
            driver.prompt_into(be.as_dyn(), &mut seq, part);
            timed("prefill", n, on, t0);
        }
        let (choices, ties) = be.sparse_choices();
        eprintln!(
            "prompt of {} tokens in {:.6} s; sparse choices {choices}, decided by ties {ties}",
            prompt.len(),
            started.elapsed().as_secs_f64()
        );
        eprintln!("on {}", be.as_dyn().name());
        be.report("prefill", profiled);
        if !last {
            let [a, _] = top_two(be.as_dyn().logits(0).unwrap());
            eprintln!("repeat top {} logprob {}", a.0, a.1);
            continue;
        }
        let decode_started = std::time::Instant::now();
        let mut step = 0;
        loop {
            let [a, b] = top_two(be.as_dyn().logits(0).unwrap());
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
            let on = before(&mut be);
            let t0 = std::time::Instant::now();
            driver.decode(be.as_dyn(), &mut seq, next);
            timed("decode", step, on, t0);
            step += 1;
        }
        eprintln!(
            "{step} steps after the prompt in {:.2} s",
            decode_started.elapsed().as_secs_f64()
        );
        be.report("decode", false);
        let (choices, ties) = be.sparse_choices();
        eprintln!("in all: sparse choices {choices}, decided by ties {ties}");
        eprintln!("row hints: {:?}", be.row_advice());
    }
}
