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

use engine_backend::cpu::CpuBackend;
use engine_backend::{
    BackendOptions, ComputeBackend, HostKvStore, KvDtype, KvLayout, ModelWeights,
};
use engine_core::{EngineConfig, EngineError, ModelArch};
use engine_kv::io::IoEngineKind;
use engine_kv::{HashDomain, KvCache, KvConfig, NvmeConfig};
use engine_scheduler::{
    FinishReason, GenerationRequest, Job, Sampling, Scheduler, StreamEvent, TokenStream, Usage,
};
use engine_weights::Dtype;
use kit::{Driver, TinyModel, TinySpec, write_gguf};
use std::sync::Arc;
use tempfile::TempDir;

#[derive(Debug, Clone)]
pub struct RigOpts {
    pub cfg: EngineConfig,
    pub tier0_slots: u32,
    /// 0 = no NVMe tier: blocks evicted from tier 0 are dropped.
    pub nvme_slots: u32,
    pub eos: Vec<u32>,
    pub kv_dtype: KvDtype,
}

impl Default for RigOpts {
    fn default() -> Self {
        RigOpts {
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
    pub backend: CpuBackend,
    pub job: Job,
    pub weights: Arc<ModelWeights>,
    pub opts: RigOpts,
    pub shapes: Vec<Shape>,
    /// The next batch is not run: it comes back with an error.
    pub fail_next_batch: bool,
    pub vocab: u32,
    _model: TinyModel,
    dir: TempDir,
}

pub fn backend_options(cfg: &EngineConfig, kv_dtype: KvDtype) -> BackendOptions {
    BackendOptions {
        block_tokens: cfg.kv_block_tokens,
        kv_dtype,
        max_batch_tokens: cfg.max_batch_tokens as usize,
        max_batch_rows: cfg.max_batch_rows as usize,
        max_context: cfg.max_context as usize,
    }
}

impl Rig {
    pub fn new(opts: RigOpts) -> Rig {
        let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0));
        let weights = Arc::new(model.open());
        let vocab = weights.config().vocab_size;
        let mut backend =
            CpuBackend::new(weights.clone(), backend_options(&opts.cfg, opts.kv_dtype)).unwrap();
        let block_bytes = backend.kv_layout().block_bytes();
        backend
            .alloc_kv_pool(opts.tier0_slots as usize, block_bytes)
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let (max_sequences, max_blocks_per_seq, max_unsealed_tokens) =
            Scheduler::<HostKvStore>::kv_limits(&opts.cfg);
        let kv = KvConfig {
            block_tokens: opts.cfg.kv_block_tokens,
            block_bytes,
            tier1_slots: 0,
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
        let cache = KvCache::new(kv, domain, backend.kv_store().unwrap()).unwrap();
        let sched = Scheduler::new(&opts.cfg, cache, vocab, &opts.eos).unwrap();
        Rig {
            sched,
            backend,
            job: Job::new(&opts.cfg),
            weights,
            shapes: Vec::new(),
            fail_next_batch: false,
            vocab,
            opts,
            _model: model,
            dir,
        }
    }

    pub fn kv_layout(&self) -> KvLayout {
        *self.backend.kv_layout()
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

    /// What the model produces for `prompt` with nothing between it and the backend: the
    /// tokens, and why they end.
    pub fn reference(&self, prompt: &[u32], max_tokens: u32) -> (Vec<u32>, FinishReason) {
        let cfg = &self.opts.cfg;
        let opts = BackendOptions {
            max_batch_tokens: cfg.max_context as usize,
            ..backend_options(cfg, self.opts.kv_dtype)
        };
        let mut be = CpuBackend::new(self.weights.clone(), opts).unwrap();
        let slots = cfg.max_context.div_ceil(cfg.kv_block_tokens);
        let block_bytes = be.kv_layout().block_bytes();
        be.alloc_kv_pool(slots as usize, block_bytes).unwrap();
        let mut driver = Driver::new(cfg.kv_block_tokens, slots);
        let mut seq = driver.prompt(&mut be, prompt);
        let mut token = driver.result.sampled_tokens[0].1;
        let mut out = Vec::new();
        loop {
            if self.opts.eos.contains(&token) {
                return (out, FinishReason::Stop);
            }
            out.push(token);
            if out.len() >= max_tokens as usize
                || prompt.len() + out.len() >= cfg.max_context as usize
            {
                return (out, FinishReason::Length);
            }
            token = driver.decode(&mut be, &mut seq, token);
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
