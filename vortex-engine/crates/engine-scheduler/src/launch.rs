//! From a model file to a running engine: weights, backend, KV pool, cache, scheduler, threads.

use crate::engine::{Engine, EngineHandle};
use crate::scheduler::Scheduler;
use engine_backend::cpu::CpuBackend;
use engine_backend::vulkan::VulkanBackend;
use engine_backend::{BackendOptions, ComputeBackend, KvDtype, KvLayout, ModelWeights};
use engine_core::{EngineConfig, EngineError, ModelConfig, Result};
use engine_kv::io::IoEngineKind;
use engine_kv::{HashDomain, KvCache, KvConfig, NvmeConfig, Tier0Store, slot_bytes_for};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// Engines this process has launched with a cache file.
static LAUNCHES: AtomicU32 = AtomicU32::new(0);

/// Which backend computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendChoice {
    /// Metal on macOS and Vulkan elsewhere; if that backend cannot be created, the CPU backend,
    /// with a warning in the log saying why.
    #[default]
    Auto,
    Cpu,
    /// macOS only. An error elsewhere, and if no device is found.
    Metal,
    /// An error if there is no Vulkan 1.3 device.
    Vulkan,
}

impl BackendChoice {
    pub fn parse(name: &str) -> Option<BackendChoice> {
        match name {
            "auto" => Some(BackendChoice::Auto),
            "cpu" => Some(BackendChoice::Cpu),
            "metal" => Some(BackendChoice::Metal),
            "vulkan" => Some(BackendChoice::Vulkan),
            _ => None,
        }
    }
}

/// What [`launch`] needs besides the model and the [`EngineConfig`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchOptions {
    pub backend: BackendChoice,
    pub kv_dtype: KvDtype,
    /// Memory for the KV blocks the backend computes on (tier 0), in bytes.
    pub kv_memory_bytes: u64,
    /// Vulkan only: host memory between the device and the file (tier 1), in bytes.
    pub kv_host_bytes: u64,
    /// A directory for the cache file (tier 2). `None`: blocks that leave memory are dropped.
    /// The file is named `vortex-kv-<process id>-<n>.bin`, is scratch, and is deleted on
    /// shutdown.
    pub kv_dir: Option<PathBuf>,
    /// Size of the cache file, in bytes.
    pub kv_file_bytes: u64,
    /// Bypass the page cache for the cache file. Turning it off is logged as a warning.
    pub direct_io: bool,
    /// How the cache file is read and written. The platform's own way is `io_uring` on Linux,
    /// which a sandbox may forbid (Docker's default seccomp profile does); the engine then
    /// refuses to start, and the thread pool has to be chosen here. Nothing falls back by
    /// itself.
    pub io_engine: IoEngineKind,
    /// Tokens that end a sequence, besides the model's own.
    pub extra_eos: Vec<u32>,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        LaunchOptions {
            backend: BackendChoice::Auto,
            kv_dtype: KvDtype::F16,
            kv_memory_bytes: 1 << 30,
            kv_host_bytes: 256 << 20,
            kv_dir: None,
            kv_file_bytes: 4 << 30,
            direct_io: true,
            io_engine: IoEngineKind::Platform,
            extra_eos: Vec::new(),
        }
    }
}

/// What was launched.
#[derive(Debug, Clone)]
pub struct EngineInfo {
    /// "cpu", "metal" or "vulkan".
    pub backend: &'static str,
    /// The device, or the CPU kernels in use.
    pub device: String,
    pub model: ModelConfig,
    /// "GGUF" or "safetensors".
    pub format: &'static str,
    pub kv_dtype: KvDtype,
    /// Bytes of KV data per block of `kv_block_tokens` tokens.
    pub block_bytes: usize,
    pub tier0_blocks: u32,
    pub tier1_blocks: u32,
    pub file_blocks: u32,
    pub kv_file: Option<PathBuf>,
    /// Tokens that end a sequence.
    pub eos: Vec<u32>,
}

/// A running engine and what it runs on.
pub struct Launched {
    pub engine: EngineHandle,
    pub info: EngineInfo,
}

fn blocks_for(bytes: u64, slot_bytes: usize) -> u32 {
    u32::try_from(bytes / slot_bytes as u64).unwrap_or(u32::MAX)
}

/// Opens `model` and starts an engine for it.
pub fn launch(model: &Path, cfg: &EngineConfig, opts: &LaunchOptions) -> Result<Launched> {
    cfg.validate()?;
    let weights = Arc::new(ModelWeights::open(model)?);
    let config = weights.config().clone();
    if cfg.max_context > config.max_position_embeddings {
        return Err(EngineError::Config(format!(
            "max_context is {}, the model takes at most {} positions",
            cfg.max_context, config.max_position_embeddings
        )));
    }
    let layout = KvLayout::for_model(&config, cfg.kv_block_tokens, opts.kv_dtype)?;
    let block_bytes = layout.block_bytes();
    let slot_bytes = slot_bytes_for(block_bytes)?;
    let tier0_blocks = blocks_for(opts.kv_memory_bytes, slot_bytes);
    let one_sequence = cfg.max_context.div_ceil(cfg.kv_block_tokens);
    if tier0_blocks < one_sequence {
        return Err(EngineError::Config(format!(
            "{} bytes of KV memory hold {tier0_blocks} blocks of {slot_bytes} bytes; one \
             sequence of {} tokens needs {one_sequence}",
            opts.kv_memory_bytes, cfg.max_context
        )));
    }
    let backend_opts = BackendOptions {
        block_tokens: cfg.kv_block_tokens,
        kv_dtype: opts.kv_dtype,
        max_batch_tokens: cfg.max_batch_tokens as usize,
        max_batch_rows: cfg.max_batch_rows as usize,
        max_context: cfg.max_context as usize,
    };
    let mut eos = config.eos_token_ids.clone();
    for &id in &opts.extra_eos {
        if id < config.vocab_size && !eos.contains(&id) {
            eos.push(id);
        }
    }
    let plan = Plan {
        cfg,
        opts,
        model,
        weights: &weights,
        backend_opts,
        block_bytes,
        slot_bytes,
        tier0_blocks,
        eos,
    };

    let wanted = match opts.backend {
        BackendChoice::Auto if cfg!(target_os = "macos") => BackendChoice::Metal,
        BackendChoice::Auto => BackendChoice::Vulkan,
        other => other,
    };
    let first = match wanted {
        BackendChoice::Metal => plan.on_metal(),
        BackendChoice::Vulkan => plan.on_vulkan(),
        _ => plan.on_cpu(),
    };
    match first {
        Err(e) if opts.backend == BackendChoice::Auto && wanted != BackendChoice::Cpu => {
            // Invariant 5: never a quiet step down.
            tracing::warn!(
                "the {wanted:?} backend cannot be used ({e}); falling back to the CPU backend"
            );
            plan.on_cpu()
        }
        other => other,
    }
}

struct Plan<'a> {
    cfg: &'a EngineConfig,
    opts: &'a LaunchOptions,
    model: &'a Path,
    weights: &'a Arc<ModelWeights>,
    backend_opts: BackendOptions,
    block_bytes: usize,
    slot_bytes: usize,
    tier0_blocks: u32,
    eos: Vec<u32>,
}

impl Plan<'_> {
    fn on_cpu(&self) -> Result<Launched> {
        let mut backend = CpuBackend::new(self.weights.clone(), self.backend_opts)?;
        backend.alloc_kv_pool(self.tier0_blocks as usize, self.block_bytes)?;
        let store = backend
            .kv_store()
            .ok_or_else(|| pool_missing(backend.name()))?;
        let device = format!("{} kernels", backend.simd_level().name());
        self.start(Box::new(backend), store, device, false)
    }

    #[cfg(target_os = "macos")]
    fn on_metal(&self) -> Result<Launched> {
        let mut backend =
            engine_backend::metal::MetalBackend::new(self.weights.clone(), self.backend_opts)?;
        backend.alloc_kv_pool(self.tier0_blocks as usize, self.block_bytes)?;
        let store = backend
            .kv_store()
            .ok_or_else(|| pool_missing(backend.name()))?;
        let device = backend.device_name().to_owned();
        self.start(Box::new(backend), store, device, false)
    }

    #[cfg(not(target_os = "macos"))]
    fn on_metal(&self) -> Result<Launched> {
        Err(EngineError::Unsupported(
            "the Metal backend exists on macOS only".to_owned(),
        ))
    }

    fn on_vulkan(&self) -> Result<Launched> {
        let mut backend = VulkanBackend::new(self.weights.clone(), self.backend_opts)?;
        if let Some(limit) = backend.context_limit() {
            // The backend refuses such batches one by one; an engine whose longer requests
            // all fail is better not started.
            return Err(EngineError::Unsupported(format!(
                "the Vulkan device `{}` computes contexts of at most {limit} tokens with this \
                 model, fewer than the {} asked for: its driver ends a kernel's loops early \
                 (Mesa's llvmpipe 22 does). Ask for a context of {limit} tokens or fewer, or \
                 use another backend",
                backend.device_name(),
                self.cfg.max_context
            )));
        }
        backend.alloc_kv_pool(self.tier0_blocks as usize, self.block_bytes)?;
        let store = backend
            .kv_store()
            .ok_or_else(|| pool_missing(backend.name()))?;
        let device = backend.device_name().to_owned();
        self.start(Box::new(backend), store, device, true)
    }

    /// `device_memory`: tier 0 is not host memory, so blocks pass through a tier 1 that is.
    fn start<S: Tier0Store + 'static>(
        &self,
        backend: Box<dyn ComputeBackend>,
        store: S,
        device: String,
        device_memory: bool,
    ) -> Result<Launched> {
        let (cfg, opts) = (self.cfg, self.opts);
        let config = self.weights.config();
        // Opening the cache file empties it, so its name is never one a user chose, and never
        // one another engine has: it carries this process's id and a count of the engines this
        // process has launched.
        let kv_file = opts.kv_dir.as_ref().map(|dir| {
            let n = LAUNCHES.fetch_add(1, Ordering::Relaxed);
            dir.join(format!("vortex-kv-{}-{n}.bin", std::process::id()))
        });
        let file_blocks = match &kv_file {
            Some(_) => blocks_for(opts.kv_file_bytes, self.slot_bytes),
            None => 0,
        };
        if kv_file.is_some() && file_blocks == 0 {
            return Err(EngineError::Config(format!(
                "a cache file of {} bytes holds no block of {} bytes",
                opts.kv_file_bytes, self.slot_bytes
            )));
        }
        let tier1_blocks = if device_memory {
            blocks_for(opts.kv_host_bytes, self.slot_bytes)
        } else {
            0
        };
        let (max_sequences, max_blocks_per_seq, max_unsealed_tokens) =
            Scheduler::<S>::kv_limits(cfg);
        let kv = KvConfig {
            block_tokens: cfg.kv_block_tokens,
            block_bytes: self.block_bytes,
            tier1_slots: tier1_blocks,
            pin_tier1: false,
            nvme: kv_file.clone().map(|path| NvmeConfig {
                path,
                slots: file_blocks,
                direct_io: opts.direct_io,
                engine: opts.io_engine,
                io_depth: 8,
                io_threads: 4,
            }),
            max_sequences,
            max_blocks_per_seq,
            max_unsealed_tokens,
            watermarks: cfg.watermarks,
        };
        let domain = HashDomain::new(
            self.model_id(),
            opts.kv_dtype.hash_tag(),
            0,
            HashDomain::SINGLE_USER_SALT,
        );
        let cache = KvCache::new(kv, domain, store)?;
        let scheduler = Scheduler::new(cfg, cache, config.vocab_size, &self.eos)?;
        let info = EngineInfo {
            backend: backend.name(),
            device,
            model: config.clone(),
            format: self.weights.format(),
            kv_dtype: opts.kv_dtype,
            block_bytes: self.block_bytes,
            tier0_blocks: self.tier0_blocks,
            tier1_blocks,
            file_blocks,
            kv_file,
            eos: self.eos.clone(),
        };
        let engine = Engine::start(cfg, scheduler, backend)?;
        Ok(Launched { engine, info })
    }

    /// Tells this model's blocks from another model's. The cache does not outlive the process,
    /// so it only has to differ between models loaded by one process.
    fn model_id(&self) -> u64 {
        let config = self.weights.config();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.model.hash(&mut hasher);
        (config.vocab_size, config.hidden_size, config.num_layers).hash(&mut hasher);
        hasher.finish()
    }
}

fn pool_missing(backend: &'static str) -> EngineError {
    EngineError::Backend {
        backend,
        reason: "the KV pool was allocated but cannot be shared with the cache".to_owned(),
    }
}
