//! Shared by the scheduler's tests: a scheduler over the real cache and the CPU backend on a
//! tiny random model, stepped by hand, and a reference to compare its output with.
//!
//! The reference ([`Rig::reference`]) is a fresh CPU backend with its own KV pool, fed the
//! prompt in one batch and then one token per batch, with no cache and no scheduler. The CPU
//! backend computes each token of a batch on its own, so whatever the scheduler does (chunks,
//! mixed batches, sharing, eviction, preemption) must give exactly the reference's tokens.

#![allow(dead_code)] // each test binary uses a different part of this module

#[path = "../../../engine-backend/tests/common/mod.rs"]
pub mod kit;

use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::vulkan::VulkanBackend;
use engine_backend::{
    BackendOptions, ComputeBackend, HostKvStore, KvDtype, KvLayout, ModelWeights,
};
use engine_core::{EngineConfig, EngineError, ModelArch};
use engine_kv::io::IoEngineKind;
use engine_kv::{HashDomain, KvCache, KvConfig, NvmeConfig, Tier0Store};
use engine_scheduler::{
    Engine, EngineHandle, FinishReason, GenerationRequest, Job, RowSampling, Sampler, Sampling,
    Scheduler, StreamEvent, TokenStream, Usage,
};
use engine_weights::Dtype;
use kit::qwen4::{Qwen4Spec, write_qwen4};
use kit::{Driver, Seq, TinySpec, write_gguf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tempfile::TempDir;

/// Which backend computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Which {
    Cpu,
    #[cfg(target_os = "macos")]
    Metal,
    /// Only as an [`EngineRig`]: its KV store is of another type than the host backends'.
    Vulkan,
}

#[derive(Debug, Clone)]
pub struct RigOpts {
    pub backend: Which,
    pub cfg: EngineConfig,
    pub tier0_slots: u32,
    /// 0 = no NVMe tier: blocks evicted from tier 0 are dropped.
    pub nvme_slots: u32,
    pub eos: Vec<u32>,
    pub kv_dtype: KvDtype,
    /// The tiny Qwen4 model, which keeps a recurrent state, instead of the tiny Qwen2.5 one.
    pub qwen4: bool,
    /// With `qwen4`: the tiny Qwen4 whose attention is sparse from position 19 on
    /// (`Qwen4Spec::sparse`).
    pub sparse: bool,
}

impl Default for RigOpts {
    fn default() -> Self {
        RigOpts {
            backend: Which::Cpu,
            cfg: EngineConfig {
                max_prefill_chunk: 48,
                max_batch_tokens: 96,
                max_batch_rows: 16,
                max_context: 256,
                max_running: 8,
                admission_lookahead: 2,
                max_queued: 32,
                ..EngineConfig::default()
            },
            tier0_slots: 160,
            nvme_slots: 64,
            eos: Vec::new(),
            kv_dtype: KvDtype::F16,
            qwen4: false,
            sparse: false,
        }
    }
}

/// What one executed batch looked like.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    /// Tokens of each prefill row.
    pub prefill: Vec<usize>,
    pub decode_rows: usize,
}

pub struct Rig {
    pub sched: Scheduler<HostKvStore>,
    pub backend: Box<dyn ComputeBackend>,
    pub job: Job,
    pub weights: Arc<ModelWeights>,
    pub opts: RigOpts,
    pub shapes: Vec<Shape>,
    /// The next batch is not run: it comes back with an error.
    pub fail_next_batch: bool,
    /// If set, the token of every decode row is not the model's but `script(token fed,
    /// position)`: a stand-in "model" whose output a test can predict.
    pub script: Option<fn(u32, u32) -> u32>,
    /// Decode rows per batch that belong to one sequence, at most.
    pub longest_chain: usize,
    pub vocab: u32,
    _model: Kept,
    dir: TempDir,
}

/// The model file, kept for as long as its weights are mapped.
pub type Kept = Box<dyn std::any::Any + Send + Sync>;

/// The backend's options for `opts`: for a model with recurrent state, a state slot per
/// running sequence, as `launch` gives it.
pub fn backend_options(opts: &RigOpts) -> BackendOptions {
    let cfg = &opts.cfg;
    BackendOptions {
        block_tokens: cfg.kv_block_tokens,
        kv_dtype: opts.kv_dtype,
        max_batch_tokens: cfg.max_batch_tokens as usize,
        max_batch_rows: cfg.max_batch_rows as usize,
        max_context: cfg.max_context as usize,
        state_slots: if opts.qwen4 {
            cfg.max_running as usize
        } else {
            0
        },
    }
}

/// A scheduler over a cache over a backend, on a model file in a temporary directory.
pub struct Parts<S: Tier0Store> {
    pub sched: Scheduler<S>,
    pub backend: Box<dyn ComputeBackend>,
    pub weights: Arc<ModelWeights>,
    pub vocab: u32,
    pub model: Kept,
    pub dir: TempDir,
}

fn block_bytes(weights: &ModelWeights, opts: &RigOpts) -> usize {
    KvLayout::for_model(weights.config(), opts.cfg.kv_block_tokens, opts.kv_dtype)
        .unwrap()
        .block_bytes()
}

/// A backend of the kind `opts` names with a pool of `slots` blocks, and the pool as the host
/// backends share it with the cache (`None` for Vulkan).
fn host_backend(
    weights: &Arc<ModelWeights>,
    opts: &RigOpts,
    backend: BackendOptions,
    slots: u32,
) -> (Box<dyn ComputeBackend>, Option<HostKvStore>) {
    let bytes = block_bytes(weights, opts);
    match opts.backend {
        Which::Cpu => {
            // Four threads whatever the machine has, so that the tests of the engine (the
            // one that counts allocations on every thread among them) run the started ones.
            let mut be =
                CpuBackend::with_threads(weights.clone(), backend, SimdLevel::best(), 4).unwrap();
            be.alloc_kv_pool(slots as usize, bytes).unwrap();
            let store = be.kv_store();
            (Box::new(be), store)
        }
        #[cfg(target_os = "macos")]
        Which::Metal => {
            let mut be =
                engine_backend::metal::MetalBackend::new(weights.clone(), backend).unwrap();
            be.alloc_kv_pool(slots as usize, bytes).unwrap();
            let store = be.kv_store();
            (Box::new(be), store)
        }
        Which::Vulkan => {
            let mut be = VulkanBackend::new(weights.clone(), backend).unwrap();
            be.alloc_kv_pool(slots as usize, bytes).unwrap();
            (Box::new(be), None)
        }
    }
}

fn scheduler_over<S: Tier0Store>(
    opts: &RigOpts,
    weights: &ModelWeights,
    store: S,
    tier1_slots: u32,
    dir: &TempDir,
) -> Scheduler<S> {
    let (max_sequences, max_blocks_per_seq, max_unsealed_tokens) =
        Scheduler::<S>::kv_limits(&opts.cfg);
    let kv = KvConfig {
        block_tokens: opts.cfg.kv_block_tokens,
        block_bytes: block_bytes(weights, opts),
        tier1_slots,
        pin_tier1: false,
        nvme: (opts.nvme_slots > 0).then(|| NvmeConfig {
            path: dir.path().join("kv_cache.bin"),
            slots: opts.nvme_slots,
            direct_io: true,
            engine: IoEngineKind::ThreadPool,
            io_depth: 4,
            io_threads: 2,
        }),
        max_sequences,
        max_blocks_per_seq,
        max_unsealed_tokens,
        watermarks: opts.cfg.watermarks,
    };
    let domain = HashDomain::new(1, opts.kv_dtype.hash_tag(), 0, HashDomain::SINGLE_USER_SALT);
    let cache = KvCache::new(kv, domain, store).unwrap();
    let state_slots = if opts.qwen4 { opts.cfg.max_running } else { 0 };
    Scheduler::new(&opts.cfg, cache, weights.config().vocab_size, &opts.eos)
        .unwrap()
        .with_state_slots(state_slots)
        .unwrap()
}

fn tiny_model(opts: &RigOpts) -> (Kept, Arc<ModelWeights>) {
    if opts.qwen4 {
        let spec = if opts.sparse {
            Qwen4Spec::sparse()
        } else {
            Qwen4Spec::joined()
        };
        let model = write_qwen4(&spec);
        let weights = Arc::new(model.open());
        return (Box::new(model), weights);
    }
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0));
    let weights = Arc::new(model.open());
    (Box::new(model), weights)
}

/// The parts for a backend that shares its pool with the cache as host memory (CPU, Metal).
pub fn parts(opts: &RigOpts) -> Parts<HostKvStore> {
    let (model, weights) = tiny_model(opts);
    let (backend, store) = host_backend(&weights, opts, backend_options(opts), opts.tier0_slots);
    let store = store.expect("the stepped rig runs on the CPU or Metal backend");
    let dir = tempfile::tempdir().unwrap();
    let sched = scheduler_over(opts, &weights, store, 0, &dir);
    Parts {
        sched,
        backend,
        vocab: weights.config().vocab_size,
        weights,
        model,
        dir,
    }
}

/// The parts for the Vulkan backend: tier 0 is device memory, so blocks pass through a tier 1
/// of host memory on their way to and from the file.
pub fn vulkan_parts(opts: &RigOpts) -> Parts<engine_backend::vulkan::VulkanKvStore> {
    let (model, weights) = tiny_model(opts);
    let mut be = VulkanBackend::new(weights.clone(), backend_options(opts)).unwrap();
    be.alloc_kv_pool(opts.tier0_slots as usize, block_bytes(&weights, opts))
        .unwrap();
    let store = be.kv_store().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let sched = scheduler_over(opts, &weights, store, 16, &dir);
    Parts {
        sched,
        backend: Box::new(be),
        vocab: weights.config().vocab_size,
        weights,
        model,
        dir,
    }
}

/// What the model produces for `prompt` with nothing between it and the backend: the tokens,
/// and why they end.
pub fn reference(
    weights: &Arc<ModelWeights>,
    opts: &RigOpts,
    prompt: &[u32],
    max_tokens: u32,
    sampling: Sampling,
) -> (Vec<u32>, FinishReason) {
    let cfg = &opts.cfg;
    let backend = BackendOptions {
        max_batch_tokens: cfg.max_context as usize,
        ..backend_options(opts)
    };
    let slots = cfg.max_context.div_ceil(cfg.kv_block_tokens);
    let (mut be, _) = host_backend(weights, opts, backend, slots);
    let be = be.as_mut();
    let mut driver = Driver::new(cfg.kv_block_tokens, slots);
    // The driver's own batch holds 4,096 tokens; the prompt goes in as one row.
    let whole = (cfg.max_context as usize).max(4096);
    driver.batch = engine_proto::ExecutionBatch::with_capacity(whole, 64, whole);
    let mut sampler = Sampler::new(weights.config().vocab_size as usize);
    // The token that follows the one at `position`: every batch here has one decode row.
    let mut choose = |be: &dyn ComputeBackend, greedy: u32, position: usize| {
        if sampling.is_greedy() {
            return greedy;
        }
        let how = RowSampling {
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            draw: sampling.draw(position as u64),
        };
        sampler.sample(be.logits(0).expect("the decode row's logits"), how)
    };
    let mut seq = Seq {
        state_slot: opts.qwen4.then_some(0),
        ..Seq::default()
    };
    driver.prompt_into(be, &mut seq, prompt);
    let mut token = choose(be, driver.result.sampled_tokens[0].1, prompt.len() - 1);
    let mut out = Vec::new();
    loop {
        if opts.eos.contains(&token) {
            return (out, FinishReason::Stop);
        }
        out.push(token);
        if out.len() >= max_tokens as usize || prompt.len() + out.len() >= cfg.max_context as usize
        {
            return (out, FinishReason::Length);
        }
        let greedy = driver.decode(be, &mut seq, token);
        token = choose(be, greedy, prompt.len() + out.len() - 1);
    }
}

impl Rig {
    pub fn new(opts: RigOpts) -> Rig {
        let Parts {
            sched,
            backend,
            weights,
            vocab,
            model,
            dir,
        } = parts(&opts);
        Rig {
            sched,
            backend,
            job: Job::new(&opts.cfg),
            weights,
            shapes: Vec::new(),
            fail_next_batch: false,
            script: None,
            longest_chain: 0,
            vocab,
            opts,
            _model: model,
            dir,
        }
    }

    pub fn cache_file(&self) -> std::path::PathBuf {
        self.dir.path().join("kv_cache.bin")
    }

    pub fn submit(&mut self, prompt: &[u32], max_tokens: u32) -> TokenStream {
        self.submit_with(prompt, max_tokens, Sampling::GREEDY)
            .expect("the request is accepted")
    }

    pub fn submit_with(
        &mut self,
        prompt: &[u32],
        max_tokens: u32,
        sampling: Sampling,
    ) -> Result<TokenStream, EngineError> {
        let (request, stream) = GenerationRequest::new(prompt.to_vec(), max_tokens, sampling)?;
        self.sched.submit(request)?;
        Ok(stream)
    }

    /// Builds one batch, runs it and applies its result. Returns false if the scheduler had
    /// nothing to compute. Checks what every batch must satisfy, and audits the cache.
    pub fn step(&mut self) -> bool {
        if !self.sched.build(&mut self.job).expect("build a batch") {
            assert!(!self.sched.in_flight());
            return false;
        }
        assert!(self.sched.in_flight());
        let cfg = &self.opts.cfg;
        let batch = &self.job.batch;
        batch.validate(cfg.kv_block_tokens).expect("a valid batch");
        assert!(batch.num_tokens() <= cfg.max_batch_tokens as usize);
        assert!(batch.num_rows() <= cfg.max_batch_rows as usize);
        assert!(batch.num_rows() > 0, "a batch has work in it");
        assert_eq!(self.job.sampling.len(), batch.num_decode_seqs as usize);
        let prefill: Vec<usize> = batch
            .rows()
            .filter(|row| !row.decode)
            .map(|row| row.tokens.len())
            .collect();
        assert!(
            prefill.iter().all(|&n| n <= cfg.max_prefill_chunk as usize),
            "a prefill row is longer than max_prefill_chunk: {prefill:?}"
        );
        self.shapes.push(Shape {
            prefill,
            decode_rows: batch.num_decode_seqs as usize,
        });

        if std::mem::take(&mut self.fail_next_batch) {
            self.job.error = Some(EngineError::Backend {
                backend: "test",
                reason: "this batch was made to fail".to_owned(),
            });
        } else if let Err(e) = self
            .backend
            .execute_batch_into(&self.job.batch, &mut self.job.result)
        {
            self.job.error = Some(e);
        }
        if let Some(script) = self.script {
            let batch = &self.job.batch;
            let first_decode = batch.num_rows() - batch.num_decode_seqs as usize;
            for (i, row) in batch.rows().skip(first_decode).enumerate() {
                let at = row.tokens.start;
                self.job.result.sampled_tokens[i].1 =
                    script(batch.token_ids[at], batch.positions[at]);
            }
        }
        // Rows of one sequence share a block table: count the longest run of decode rows with
        // the same table at consecutive positions.
        let batch = &self.job.batch;
        let mut run = 0usize;
        let mut previous: Option<(Vec<u32>, u32)> = None;
        for row in batch.rows().filter(|row| row.decode) {
            let position = batch.positions[row.tokens.start];
            let same = previous
                .as_ref()
                .is_some_and(|(table, p)| table == row.block_table && *p + 1 == position);
            run = if same { run + 1 } else { 1 };
            self.longest_chain = self.longest_chain.max(run);
            previous = Some((row.block_table.to_vec(), position));
        }
        self.sched.complete(&self.job).expect("apply the result");
        self.audit("after a batch");
        true
    }

    pub fn audit(&self, context: &str) {
        if let Err(violation) = self.sched.cache().audit() {
            panic!("{context}: {violation}");
        }
    }

    /// Steps until every request has finished. Waits for NVMe transfers where the scheduler
    /// does.
    pub fn run(&mut self) {
        let mut idle = 0u32;
        while self.sched.live() > 0 {
            if self.step() {
                idle = 0;
                continue;
            }
            idle += 1;
            assert!(
                idle < 20_000,
                "the scheduler makes no progress: {:?}, {:?}",
                self.sched.stats(),
                self.sched.cache().usage()
            );
            self.sched.poll();
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
    }

    /// Lets the cache finish what it is writing and reading.
    pub fn settle(&mut self) {
        for _ in 0..20_000 {
            assert!(!self.step(), "settle is for a scheduler with no requests");
            if !self.sched.io_pending() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
        panic!("NVMe transfers never finished");
    }

    /// The greedy [`reference`] output.
    pub fn reference(&self, prompt: &[u32], max_tokens: u32) -> (Vec<u32>, FinishReason) {
        reference(
            &self.weights,
            &self.opts,
            prompt,
            max_tokens,
            Sampling::GREEDY,
        )
    }
}

/// The same parts as [`Rig`], running as an [`Engine`]: two threads and the rings.
pub struct EngineRig {
    pub engine: EngineHandle,
    pub weights: Arc<ModelWeights>,
    pub opts: RigOpts,
    pub vocab: u32,
    _model: Kept,
    dir: TempDir,
}

impl EngineRig {
    pub fn new(opts: RigOpts) -> EngineRig {
        Self::with_backend(opts, |backend| backend)
    }

    /// As [`new`](Self::new), with the backend wrapped by `wrap`.
    pub fn with_backend(
        opts: RigOpts,
        wrap: impl FnOnce(Box<dyn ComputeBackend>) -> Box<dyn ComputeBackend>,
    ) -> EngineRig {
        if opts.backend == Which::Vulkan {
            let parts = vulkan_parts(&opts);
            return Self::start(opts, parts, wrap);
        }
        let parts = parts(&opts);
        Self::start(opts, parts, wrap)
    }

    fn start<S: Tier0Store + 'static>(
        opts: RigOpts,
        parts: Parts<S>,
        wrap: impl FnOnce(Box<dyn ComputeBackend>) -> Box<dyn ComputeBackend>,
    ) -> EngineRig {
        let Parts {
            sched,
            backend,
            weights,
            vocab,
            model,
            dir,
        } = parts;
        let engine = Engine::start(&opts.cfg, sched, wrap(backend)).expect("start the engine");
        EngineRig {
            engine,
            weights,
            opts,
            vocab,
            _model: model,
            dir,
        }
    }

    pub fn cache_file(&self) -> std::path::PathBuf {
        self.dir.path().join("kv_cache.bin")
    }

    pub fn submit(&self, prompt: &[u32], max_tokens: u32, sampling: Sampling) -> TokenStream {
        let (request, stream) =
            GenerationRequest::new(prompt.to_vec(), max_tokens, sampling).unwrap();
        self.engine
            .submit(request)
            .expect("the request is accepted");
        stream
    }

    pub fn reference(
        &self,
        prompt: &[u32],
        max_tokens: u32,
        sampling: Sampling,
    ) -> (Vec<u32>, FinishReason) {
        reference(&self.weights, &self.opts, prompt, max_tokens, sampling)
    }
}

/// Waits for a stream to end. Returns its tokens and its final event.
pub fn collect(stream: &mut TokenStream) -> (Vec<u32>, FinishReason, Usage) {
    let deadline = Instant::now() + Duration::from_secs(120);
    let mut tokens = Vec::new();
    loop {
        match stream.try_next() {
            Some(StreamEvent::Token(t)) => tokens.push(t),
            Some(StreamEvent::Done { reason, usage }) => return (tokens, reason, usage),
            None => {
                assert!(
                    !stream.is_abandoned(),
                    "the stream was dropped by the engine"
                );
                assert!(Instant::now() < deadline, "the stream never ended");
                std::thread::sleep(Duration::from_micros(200));
            }
        }
    }
}

/// Everything a stream holds right now: its tokens, and its final event if it has ended.
pub fn drain(stream: &mut TokenStream) -> (Vec<u32>, Option<(FinishReason, Usage)>) {
    let mut tokens = Vec::new();
    let mut done = None;
    while let Some(event) = stream.try_next() {
        match event {
            StreamEvent::Token(t) => {
                assert!(done.is_none(), "a token after the final event");
                tokens.push(t);
            }
            StreamEvent::Done { reason, usage } => {
                assert!(done.is_none(), "two final events");
                done = Some((reason, usage));
            }
        }
    }
    (tokens, done)
}

/// Asserts that a finished stream holds exactly the reference's output.
pub fn assert_matches_reference(rig: &Rig, stream: &mut TokenStream, prompt: &[u32], max: u32) {
    let (tokens, done) = drain(stream);
    let (want, why) = rig.reference(prompt, max);
    let (reason, usage) = done.expect("the stream has ended");
    assert_eq!(
        tokens,
        want,
        "a prompt of {} tokens: the scheduler's output is not the reference's",
        prompt.len()
    );
    assert_eq!(reason, why);
    assert_eq!(usage.prompt_tokens as usize, prompt.len());
    assert_eq!(usage.completion_tokens as usize, want.len());
}
