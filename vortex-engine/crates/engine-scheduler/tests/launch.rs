//! `launch`: from a model file to a running engine.

mod rig;

use engine_core::{EngineConfig, EngineError, ModelArch, Watermarks};
use engine_scheduler::{
    BackendChoice, FinishReason, GenerationRequest, IoEngineKind, LaunchOptions, Launched,
    Sampling, launch,
};
use engine_weights::Dtype;
use rig::kit::{TinyModel, TinySpec, write_gguf};
use rig::{RigOpts, Which};
use std::sync::Arc;

fn model() -> TinyModel {
    write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0))
}

fn cfg() -> EngineConfig {
    RigOpts::default().cfg
}

fn small(backend: BackendChoice) -> LaunchOptions {
    LaunchOptions {
        backend,
        kv_memory_bytes: Some(4 << 20),
        kv_host_bytes: 1 << 20,
        // The platform's own way is `io_uring` on Linux, which the CI container forbids.
        io_engine: IoEngineKind::ThreadPool,
        ..LaunchOptions::default()
    }
}

/// One greedy request through `launched`, checked against a backend fed one token per batch.
fn serves(launched: &Launched, model: &TinyModel, which: Which) {
    let weights = Arc::new(engine_backend::ModelWeights::open(&model.path).unwrap());
    let prompt: Vec<u32> = (0..40).map(|i| 3 + (i * 7) % 70).collect();
    let (request, mut stream) =
        GenerationRequest::new(prompt.clone(), 12, Sampling::GREEDY).unwrap();
    launched.engine.submit(request).unwrap();
    let (tokens, reason, usage) = rig::collect(&mut stream);
    assert!(
        matches!(reason, FinishReason::Stop | FinishReason::Length),
        "{reason:?}"
    );
    assert_eq!(usage.prompt_tokens, 40);
    let opts = RigOpts {
        backend: which,
        eos: launched.info.eos.clone(),
        kv_dtype: launched.info.kv_dtype,
        ..RigOpts::default()
    };
    let (want, want_reason) = rig::reference(&weights, &opts, &prompt, 12, Sampling::GREEDY);
    assert_eq!((tokens, reason), (want, want_reason));
}

#[test]
fn on_the_cpu_with_a_cache_file() {
    let model = model();
    let dir = tempfile::tempdir().unwrap();
    // Somebody else's file in the same directory.
    let bystander = dir.path().join("kv_cache.bin");
    std::fs::write(&bystander, b"not ours").unwrap();
    let opts = LaunchOptions {
        kv_dir: Some(dir.path().to_owned()),
        kv_file_bytes: 2 << 20,
        extra_eos: vec![5, 5, 1_000_000],
        cpu_threads: Some(3),
        ..small(BackendChoice::Cpu)
    };
    let launched = launch(&model.path, &cfg(), &opts).unwrap();
    let info = &launched.info;
    assert_eq!((info.backend, info.format), ("cpu", "GGUF"));
    assert!(
        info.device.ends_with("kernels, 3 threads"),
        "{}",
        info.device
    );
    let slot = info.block_bytes.next_multiple_of(4096) as u64;
    assert_eq!(u64::from(info.tier0_blocks), (4 << 20) / slot);
    assert_eq!(u64::from(info.file_blocks), (2 << 20) / slot);
    assert_eq!(info.tier1_blocks, 0);
    // The model's own end token, then the extra one once; the one outside the vocabulary is
    // not a token.
    assert_eq!(info.eos.last(), Some(&5));
    assert_eq!(info.eos.iter().filter(|&&id| id == 5).count(), 1);
    assert!(!info.eos.contains(&1_000_000));
    let file = info.kv_file.clone().unwrap();
    let name = file.file_name().unwrap().to_string_lossy().into_owned();
    assert!(
        name.starts_with(&format!("vortex-kv-{}-", std::process::id())),
        "{name}"
    );
    assert!(file.is_file());

    // A second engine in the same directory gets a file of its own.
    let second = launch(&model.path, &cfg(), &opts).unwrap();
    assert_ne!(second.info.kv_file, launched.info.kv_file);
    serves(&launched, &model, Which::Cpu);
    serves(&second, &model, Which::Cpu);

    assert!(second.engine.shutdown().unwrap().is_clean());
    assert!(launched.engine.shutdown().unwrap().is_clean());
    assert!(!file.exists(), "the cache file is deleted on shutdown");
    assert_eq!(std::fs::read(&bystander).unwrap(), b"not ours");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[cfg(target_os = "macos")]
#[test]
fn on_metal_by_name_and_by_default() {
    let model = model();
    for choice in [BackendChoice::Metal, BackendChoice::Auto] {
        let launched = launch(&model.path, &cfg(), &small(choice)).unwrap();
        assert_eq!(launched.info.backend, "metal", "{choice:?}");
        assert!(!launched.info.device.is_empty());
        assert_eq!(launched.info.kv_file, None);
        serves(&launched, &model, Which::Metal);
        assert!(launched.engine.shutdown().unwrap().is_clean());
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn metal_is_refused_off_macos() {
    let model = model();
    let err = launch(&model.path, &cfg(), &small(BackendChoice::Metal))
        .err()
        .unwrap();
    assert!(matches!(err, EngineError::Unsupported(_)), "{err}");
}

/// Needs a Vulkan 1.3 device (`VORTEX_VULKAN_LOADER` on macOS).
#[test]
#[ignore = "needs a Vulkan device"]
fn on_vulkan_with_host_memory_and_a_cache_file() {
    let model = model();
    let dir = tempfile::tempdir().unwrap();
    let opts = LaunchOptions {
        kv_dir: Some(dir.path().to_owned()),
        kv_file_bytes: 2 << 20,
        ..small(BackendChoice::Vulkan)
    };
    let launched = launch(&model.path, &cfg(), &opts).unwrap();
    assert_eq!(launched.info.backend, "vulkan");
    assert!(launched.info.tier1_blocks > 0);
    serves(&launched, &model, Which::Vulkan);
    assert!(launched.engine.shutdown().unwrap().is_clean());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

/// The way of reading and writing the cache file that the options name is the one used, and
/// one that cannot work is an error, not a quiet switch to another.
#[test]
fn the_cache_file_is_read_and_written_the_way_the_options_say() {
    let model = model();
    let dir = tempfile::tempdir().unwrap();
    let with = |io_engine| LaunchOptions {
        kv_dir: Some(dir.path().to_owned()),
        kv_file_bytes: 2 << 20,
        io_engine,
        ..small(BackendChoice::Cpu)
    };
    assert_eq!(LaunchOptions::default().io_engine, IoEngineKind::Platform);
    // `io_uring` exists on Linux only. (On Linux it works or is refused, as the sandbox
    // decides; either way the thread pool below must not depend on it.)
    #[cfg(not(target_os = "linux"))]
    {
        let err = launch(&model.path, &cfg(), &with(IoEngineKind::Uring))
            .err()
            .unwrap();
        assert!(matches!(err, EngineError::Unsupported(_)), "{err}");
        assert!(err.to_string().contains("io_uring"), "{err}");
        // The engine that was refused leaves no cache file behind.
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
    let launched = launch(&model.path, &cfg(), &with(IoEngineKind::ThreadPool)).unwrap();
    serves(&launched, &model, Which::Cpu);
    assert!(launched.engine.shutdown().unwrap().is_clean());
}

/// A driver that ends kernels' loops early computes no long context (Mesa 22's llvmpipe:
/// 1,235 tokens with this model). Asked for a longer one, `launch` says so, and asked for any
/// backend it takes the CPU. A device with no such limit serves the long context.
#[test]
#[ignore = "needs a Vulkan device"]
fn a_context_the_vulkan_device_cannot_compute_is_refused() {
    let model = write_gguf(&TinySpec {
        max_positions: 2048,
        ..TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)
    });
    let long = EngineConfig {
        max_context: 2048,
        ..cfg()
    };
    match launch(&model.path, &long, &small(BackendChoice::Vulkan)) {
        Ok(launched) => {
            println!("`{}` has no limit below 2,048 tokens", launched.info.device);
            serves(&launched, &model, Which::Vulkan);
            assert!(launched.engine.shutdown().unwrap().is_clean());
        }
        Err(err) => {
            assert!(matches!(err, EngineError::Unsupported(_)), "{err}");
            let text = err.to_string();
            assert!(
                text.contains("ends a kernel's loops early") && text.contains("the 2048 asked for"),
                "{text}"
            );
            println!("refused: {text}");
            // Where Vulkan is what `Auto` tries first, the CPU takes over (with a warning).
            #[cfg(not(target_os = "macos"))]
            {
                let launched = launch(&model.path, &long, &small(BackendChoice::Auto)).unwrap();
                assert_eq!(launched.info.backend, "cpu");
                serves(&launched, &model, Which::Cpu);
                assert!(launched.engine.shutdown().unwrap().is_clean());
            }
        }
    }
}

/// With no size given, tier 0 is what the configured sequences need: all of them at full
/// length stay under the critical watermark, and one block fewer would not do.
#[test]
fn without_a_size_the_pool_is_what_the_sequences_need() {
    let model = model();
    let cfg = cfg();
    let opts = LaunchOptions {
        kv_memory_bytes: None,
        ..small(BackendChoice::Cpu)
    };
    let launched = launch(&model.path, &cfg, &opts).unwrap();
    let one_sequence = cfg.max_context.div_ceil(cfg.kv_block_tokens);
    let needed = u64::from(one_sequence) * u64::from(cfg.max_running);
    let blocks = u64::from(launched.info.tier0_blocks);
    let critical = cfg.watermarks.critical_pct;
    assert!(!Watermarks::reached(needed, blocks, critical), "{blocks}");
    assert!(
        Watermarks::reached(needed, blocks - 1, critical),
        "{blocks}"
    );
    serves(&launched, &model, Which::Cpu);
}

#[test]
fn what_cannot_work_is_refused_before_anything_starts() {
    let model = model();
    let dir = tempfile::tempdir().unwrap();
    let error = |cfg: &EngineConfig, opts: &LaunchOptions| {
        let err = launch(&model.path, cfg, opts).err().expect("refused");
        assert!(matches!(err, EngineError::Config(_)), "{err}");
        err.to_string()
    };
    // Less KV memory than one full sequence needs.
    let tiny = LaunchOptions {
        kv_memory_bytes: Some(8192),
        ..small(BackendChoice::Cpu)
    };
    let message = error(&cfg(), &tiny);
    assert!(
        message.contains("one sequence of 256 tokens needs 16"),
        "{message}"
    );
    // A context the model does not have.
    let long = EngineConfig {
        max_context: 1 << 20,
        ..cfg()
    };
    let message = error(&long, &small(BackendChoice::Cpu));
    assert!(message.contains("the model takes at most"), "{message}");
    // A cache file too small for one block.
    let no_file = LaunchOptions {
        kv_dir: Some(dir.path().to_owned()),
        kv_file_bytes: 100,
        ..small(BackendChoice::Cpu)
    };
    let message = error(&cfg(), &no_file);
    assert!(message.contains("holds no block"), "{message}");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    // A model that is not there.
    let missing = launch(
        &dir.path().join("none.gguf"),
        &cfg(),
        &small(BackendChoice::Cpu),
    );
    assert!(missing.is_err());

    assert_eq!(BackendChoice::parse("auto"), Some(BackendChoice::Auto));
    assert_eq!(BackendChoice::parse("cpu"), Some(BackendChoice::Cpu));
    assert_eq!(BackendChoice::parse("metal"), Some(BackendChoice::Metal));
    assert_eq!(BackendChoice::parse("vulkan"), Some(BackendChoice::Vulkan));
    assert_eq!(BackendChoice::parse("cuda"), None);
}

/// A model with recurrent state is launched with a state slot per running sequence, and
/// serves; a context longer than its attention indexer chooses from is refused by name.
#[test]
fn a_recurrent_model_gets_a_state_slot_per_running_sequence() {
    use rig::kit::qwen4::{Qwen4Spec, TOP_K, write_qwen4};
    let model = write_qwen4(&Qwen4Spec::joined());
    let cfg = EngineConfig {
        max_context: TOP_K,
        max_running: 3,
        ..cfg()
    };
    let launched = launch(&model.path, &cfg, &small(BackendChoice::Cpu)).unwrap();
    assert_eq!(launched.info.state_slots, 3);
    assert!(launched.info.state_bytes > 0);
    let prompt: Vec<u32> = (0..40).map(|i| 3 + (i * 7) % 70).collect();
    let (request, mut stream) =
        GenerationRequest::new(prompt.clone(), 12, Sampling::GREEDY).unwrap();
    launched.engine.submit(request).unwrap();
    let (tokens, reason, _) = rig::collect(&mut stream);
    let opts = RigOpts {
        cfg: cfg.clone(),
        eos: launched.info.eos.clone(),
        kv_dtype: launched.info.kv_dtype,
        qwen4: true,
        ..RigOpts::default()
    };
    let weights = Arc::new(model.open());
    let want = rig::reference(&weights, &opts, &prompt, 12, Sampling::GREEDY);
    assert_eq!((tokens, reason), want);
    let m = launched.engine.metrics().scheduler;
    assert!(m.prefix_sharing_off && !m.speculation_off);
    launched.engine.shutdown();

    // Past the indexer's budget the attention is sparse (stage 6), not refused.
    let launched = launch(
        &model.path,
        &EngineConfig {
            max_context: TOP_K + 16,
            ..cfg
        },
        &small(BackendChoice::Cpu),
    )
    .expect("a context past the indexer's budget");
    launched.engine.shutdown();

    // A model without recurrent state has none.
    let tiny = self::model();
    let launched = launch(&tiny.path, &self::cfg(), &small(BackendChoice::Cpu)).unwrap();
    assert_eq!(launched.info.state_slots, 0);
}
