//! From a model file to a running engine: weights, backend, KV pool, cache, scheduler, threads.

use crate::engine::{Engine, EngineHandle};
use crate::scheduler::Scheduler;
use engine_backend::cpu::{CpuBackend, SimdLevel};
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
    /// Memory for the KV blocks the backend computes on (tier 0), in bytes. `None`: what
    /// `max_running` sequences of `max_context` tokens need, and at most
    /// [`DEFAULT_KV_MEMORY_CAP`] where that is enough for one sequence.
    pub kv_memory_bytes: Option<u64>,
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
    /// CPU backend only: the threads a batch is computed on. `None`:
    /// [`engine_backend::cpu::default_threads`].
    pub cpu_threads: Option<usize>,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        LaunchOptions {
            backend: BackendChoice::Auto,
            kv_dtype: KvDtype::F16,
            kv_memory_bytes: None,
            kv_host_bytes: 256 << 20,
            kv_dir: None,
            kv_file_bytes: 4 << 30,
            direct_io: true,
            io_engine: IoEngineKind::Platform,
            extra_eos: Vec::new(),
            cpu_threads: None,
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
    /// Recurrent-state slots the backend keeps, one per running sequence (0 for a model
    /// without recurrent state).
    pub state_slots: u32,
    /// Bytes of one slot's state.
    pub state_bytes: u64,
}

/// A running engine and what it runs on.
pub struct Launched {
    pub engine: EngineHandle,
    pub info: EngineInfo,
}

fn blocks_for(bytes: u64, slot_bytes: usize) -> u32 {
    u32::try_from(bytes / slot_bytes as u64).unwrap_or(u32::MAX)
}

/// The most tier 0 memory taken where [`LaunchOptions::kv_memory_bytes`] gives none, unless
/// one sequence needs more.
pub const DEFAULT_KV_MEMORY_CAP: u64 = 1 << 30;

/// Tier 0 blocks where the options give no size: enough for `running` sequences of
/// `one_sequence` blocks each to stay under the critical watermark (at which a sequence is
/// preempted), but no more than [`DEFAULT_KV_MEMORY_CAP`] holds, unless one sequence needs
/// more. With fewer blocks than every sequence at full length needs, the cache does what it
/// does with any size that is given: it evicts, and at the critical mark preempts.
fn automatic_tier0_blocks(
    one_sequence: u32,
    running: u32,
    critical_pct: u8,
    slot_bytes: usize,
) -> u32 {
    // The smallest pool that `blocks` blocks do not fill to the critical mark.
    let above = |blocks: u64| blocks * 100 / u64::from(critical_pct.max(1)) + 1;
    let full_house = above(u64::from(one_sequence) * u64::from(running));
    let cap = (DEFAULT_KV_MEMORY_CAP / slot_bytes as u64).max(above(u64::from(one_sequence)));
    u32::try_from(full_house.min(cap)).unwrap_or(u32::MAX)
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
    let one_sequence = cfg.max_context.div_ceil(cfg.kv_block_tokens);
    let tier0_blocks = match opts.kv_memory_bytes {
        Some(bytes) => blocks_for(bytes, slot_bytes),
        None => automatic_tier0_blocks(
            one_sequence,
            cfg.max_running,
            cfg.watermarks.critical_pct,
            slot_bytes,
        ),
    };
    if tier0_blocks < one_sequence {
        return Err(EngineError::Config(format!(
            "{} bytes of KV memory hold {tier0_blocks} blocks of {slot_bytes} bytes; one \
             sequence of {} tokens needs {one_sequence}",
            opts.kv_memory_bytes
                .unwrap_or(u64::from(tier0_blocks) * slot_bytes as u64),
            cfg.max_context
        )));
    }
    let backend_opts = BackendOptions {
        block_tokens: cfg.kv_block_tokens,
        kv_dtype: opts.kv_dtype,
        max_batch_tokens: cfg.max_batch_tokens as usize,
        max_batch_rows: cfg.max_batch_rows as usize,
        max_context: cfg.max_context as usize,
        // A model with recurrent state needs one slot per sequence that computes.
        state_slots: if config.recurrent_state_bytes() > 0 {
            cfg.max_running as usize
        } else {
            0
        },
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
    if opts.cpu_threads.is_some() && wanted != BackendChoice::Cpu {
        // Invariant 5: an option that does nothing says so.
        tracing::warn!(
            "a number of CPU threads was given, and the {wanted:?} backend has none: it is \
             used only if the engine falls back to the CPU backend"
        );
    }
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
        let mut backend = CpuBackend::with_threads(
            self.weights.clone(),
            self.backend_opts,
            SimdLevel::best(),
            self.opts
                .cpu_threads
                .unwrap_or_else(engine_backend::cpu::default_threads),
        )?;
        backend.alloc_kv_pool(self.tier0_blocks as usize, self.block_bytes)?;
        let store = backend
            .kv_store()
            .ok_or_else(|| pool_missing(backend.name()))?;
        let device = format!(
            "{} kernels, {} thread{}",
            backend.simd_level().name(),
            backend.threads(),
            if backend.threads() == 1 { "" } else { "s" }
        );
        self.start(Box::new(backend), store, device, false)
    }

    #[cfg(target_os = "macos")]
    fn on_metal(&self) -> Result<Launched> {
        let mut backend = engine_backend::metal::MetalBackend::with_weight_residency(
            self.weights.clone(),
            self.backend_opts,
            std::env::var("VORTEX_RESIDENT_WEIGHTS").is_ok_and(|v| v == "1"),
        )?;
        // Explicit opt-in: SIMD matrix arithmetic changes rounding during prefill.
        backend.set_grouped_experts(std::env::var("VORTEX_GROUPED_MOE").is_ok_and(|v| v == "1"));
        backend.set_simd_prefill(
            std::env::var("VORTEX_SIMD_DELTA").is_ok_and(|v| v == "1"),
            std::env::var("VORTEX_SIMD_Q8").is_ok_and(|v| v == "1"),
        );
        backend.set_delta_rows(std::env::var("VORTEX_DELTA_ROWS").is_ok_and(|v| v == "1"));
        backend.set_split_q8(std::env::var("VORTEX_SPLIT_Q8").is_ok_and(|v| v == "1"));
        backend.set_large_q8(std::env::var("VORTEX_LARGE_Q8").is_ok_and(|v| v == "1"));
        backend.set_paired_gate(std::env::var("VORTEX_PAIRED_GATE").is_ok_and(|v| v == "1"));
        backend.set_narrow_q8(std::env::var("VORTEX_NARROW_Q8").is_ok_and(|v| v == "1"));
        backend.set_token_major_attention(
            std::env::var("VORTEX_TOKEN_MAJOR_ATTENTION").is_ok_and(|v| v == "1"),
        );
        backend.set_fused_experts(std::env::var("VORTEX_FUSED_MOE").is_ok_and(|v| v == "1"));
        backend.set_prefill_tiles(
            std::env::var("VORTEX_WIDE_Q8").is_ok_and(|v| v == "1"),
            std::env::var("VORTEX_ADAPTIVE_MOE").is_ok_and(|v| v == "1"),
        );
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
        let state_slots = self.backend_opts.state_slots as u32;
        let scheduler = Scheduler::new(cfg, cache, config.vocab_size, &self.eos)?
            .with_state_slots(state_slots)?;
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
            state_slots,
            state_bytes: config.recurrent_state_bytes(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::Watermarks;

    #[test]
    fn the_automatic_pool_is_what_the_sequences_need_and_no_more_than_the_cap() {
        // Qwen2.5-0.5B, half floats: 196,608 bytes a block. 8 sequences of 4,512 tokens are
        // 2,256 blocks; 2,375 is the smallest pool they do not fill to 95 %.
        let blocks = automatic_tier0_blocks(282, 8, 95, 196_608);
        assert_eq!(blocks, 2375);
        assert!(!Watermarks::reached(2256, u64::from(blocks), 95));
        assert!(Watermarks::reached(2256, u64::from(blocks) - 1, 95));
        // The defaults (16 sequences of 4,096 tokens) on the same model: 4,312 blocks, 808 MiB.
        assert_eq!(automatic_tier0_blocks(256, 16, 95, 196_608), 4312);
        // Blocks of 2 MiB: every sequence at full length would need 8.4 GiB; the cap holds 512
        // blocks, two sequences.
        assert_eq!(automatic_tier0_blocks(256, 16, 95, 2 << 20), 512);
        // Blocks of 8 MiB: the cap holds 128, fewer than one sequence, which gets what it
        // needs to stay under the mark.
        let one = automatic_tier0_blocks(256, 16, 95, 8 << 20);
        assert_eq!(one, 270);
        assert!(!Watermarks::reached(256, u64::from(one), 95));
        // One sequence at a time, and a mark of 100 %.
        assert_eq!(automatic_tier0_blocks(256, 1, 95, 196_608), 270);
        assert_eq!(automatic_tier0_blocks(256, 2, 100, 196_608), 513);
    }
}
