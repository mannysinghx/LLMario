//! The scheduler and the engine on the GPU backends.
//!
//! The reference here is the same backend fed one token per batch, so a difference is the
//! scheduler's doing (mixed batches, chunks, several rows of one sequence, blocks shared,
//! spilled and restored), not the device's arithmetic. The device against the CPU is
//! `engine-backend`'s parity tests.
//!
//! Metal runs wherever the tests run on macOS. Vulkan needs a device, so its test is ignored
//! by default, like `engine-backend`'s: `cargo test -p engine-scheduler --test devices --
//! --ignored` (on a Mac with `VORTEX_VULKAN_LOADER` naming MoltenVK's loader).

mod rig;

use engine_core::{EngineConfig, SpeculationConfig, Watermarks};
use engine_scheduler::Sampling;
use rig::kit::Rng;
use rig::{EngineRig, RigOpts, Which, collect};
use std::time::{Duration, Instant};

fn opts(backend: Which) -> RigOpts {
    RigOpts {
        backend,
        cfg: EngineConfig {
            max_running: 4,
            admission_lookahead: 2,
            max_prefill_chunk: 24,
            max_batch_tokens: 64,
            max_batch_rows: 12,
            speculation: SpeculationConfig {
                enabled: true,
                ngram: 2,
                max_draft: 5,
                min_acceptance_pct: 50,
            },
            // Low enough that cached blocks go to the file and come back.
            watermarks: Watermarks {
                low_pct: 1,
                high_pct: 2,
                critical_pct: 95,
            },
            ..RigOpts::default().cfg
        },
        tier0_slots: 64,
        nvme_slots: 64,
        ..RigOpts::default()
    }
}

/// Eight requests, in two waves so that the second finds the shared prompt in the cache file:
/// greedy and sampled, prompts that repeat (so drafts are made) after a shared start.
fn serve(backend: Which) {
    let rig = EngineRig::new(opts(backend));
    let mut rng = Rng::new(60);
    let system = rng.tokens(5 * 16, rig.vocab);
    let cases: Vec<(Vec<u32>, u32, Sampling)> = (0..8u64)
        .map(|i| {
            let phrase = rng.tokens(3 + i as usize % 3, rig.vocab);
            let mut prompt = if i % 4 == 3 {
                Vec::new()
            } else {
                system.clone()
            };
            prompt.extend(phrase.iter().cycle().take(14 + 3 * i as usize));
            let sampling = if i % 2 == 0 {
                Sampling::GREEDY
            } else {
                Sampling {
                    temperature: 0.8,
                    top_p: 0.9,
                    seed: i,
                }
            };
            (prompt, 30 + 4 * i as u32, sampling)
        })
        .collect();
    for wave in cases.chunks(4) {
        let mut streams: Vec<_> = wave
            .iter()
            .map(|(prompt, max, sampling)| rig.submit(prompt, *max, *sampling))
            .collect();
        for (stream, (prompt, max, sampling)) in streams.iter_mut().zip(wave) {
            let (tokens, reason, _) = collect(stream);
            let (want, why) = rig.reference(prompt, *max, *sampling);
            assert_eq!(tokens, want, "{backend:?}: a prompt of {}", prompt.len());
            assert_eq!(reason, why);
        }
        // Let what the wave left behind go where the watermarks send it: wait until no
        // transfer is in flight and the counters have stood still for a moment.
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut last = rig.engine.metrics();
        let mut still_since = Instant::now();
        while still_since.elapsed() < Duration::from_millis(30) {
            assert!(Instant::now() < deadline, "{last:?}");
            std::thread::sleep(Duration::from_millis(1));
            let now = rig.engine.metrics();
            if now != last || now.usage.io_pending > 0 {
                last = now;
                still_since = Instant::now();
            }
        }
    }
    let metrics = rig.engine.metrics();
    println!("{backend:?}: {:?}\n  {:?}", metrics.scheduler, metrics.kv);
    assert_eq!(metrics.scheduler.completed, 8);
    assert!(
        metrics.scheduler.drafted_tokens > 20,
        "{:?}",
        metrics.scheduler
    );
    assert!(metrics.kv.rolled_back > 0, "{:?}", metrics.kv);
    assert!(metrics.kv.prefix_hit_blocks >= 15, "{:?}", metrics.kv);
    // The second wave's shared prompt came back from the file, or (Vulkan) from tier 1.
    assert!(
        metrics.kv.spilled + metrics.kv.moved_to_tier1 > 0,
        "{:?}",
        metrics.kv
    );
    assert!(
        metrics.kv.restored + metrics.kv.promoted_from_tier1 > 0,
        "{:?}",
        metrics.kv
    );
    assert_eq!(metrics.kv.io_errors, 0);
    let report = rig.engine.shutdown().unwrap();
    assert!(report.is_clean(), "{backend:?}: {report:?}");
    assert!(!rig.cache_file().exists());
}

#[test]
fn the_engine_on_the_cpu_backend() {
    serve(Which::Cpu);
}

#[cfg(target_os = "macos")]
#[test]
fn the_engine_on_metal() {
    serve(Which::Metal);
}

#[test]
#[ignore = "needs a Vulkan 1.3 device"]
fn the_engine_on_vulkan() {
    serve(Which::Vulkan);
}
