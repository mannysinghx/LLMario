//! The scheduler: which sequences compute what in the next batch.
//!
//! [`Scheduler`] owns the KV cache and every request. It is driven by one thread, in a loop of
//! two calls: [`build`](Scheduler::build) fills a [`Job`] with the next batch, the backend runs
//! it, and [`complete`](Scheduler::complete) applies the result. It never touches the backend
//! itself, so it can be tested without threads, and `Engine` can put the backend on a thread of
//! its own.
//!
//! # A request's life
//!
//! A request's tokens are one list: the prompt, then what the model produced. `fed` of them
//! have their keys and values in the cache. The request is **prefilling** while more than one
//! token is not fed, and **decoding** when exactly the last one is not: feeding that token as a
//! decode row yields the next.
//!
//! 1. **Queued.** [`submit`](Scheduler::submit) puts it in arrival order.
//! 2. **Begun.** Admission calls `KvCache::begin_sequence`, which pins the cached blocks of the
//!    prompt's longest known prefix and starts reading back those that are on NVMe.
//!    `admission_lookahead` requests are begun beyond the `max_running` that compute, so their
//!    restores overlap the running sequences' compute.
//! 3. **Running.** Each batch takes at most `max_prefill_chunk` prompt tokens of a prefilling
//!    sequence (a long prompt cannot stall the others) and one token of every decoding one.
//! 4. **Finished**: an end-of-sequence token, `max_tokens`, a full context, cancellation or a
//!    failure. Its sealed blocks stay in the cache for later requests.
//!
//! # Sharing a prefix that is still being computed
//!
//! Requests that arrive together with the same system prompt would each find nothing cached and
//! each compute it. Admission therefore holds a request back while a begun sequence is still
//! computing tokens the two have in common, and begins it once those blocks are sealed, so it
//! reuses them.
//!
//! # When tier 0 is full
//!
//! `KvCache::append` never waits for the disk. If it cannot give a sequence its blocks, the
//! sequence sits the batch out. If nothing at all can run and no eviction is in flight, the
//! youngest begun sequence is preempted (released, and begun again later from its tokens, most
//! of which are then cached blocks); a request that cannot run even alone is failed.
//!
//! # Speculation
//!
//! With `speculation.enabled`, a decoding sequence may get more than one row in a batch. The
//! last `ngram` tokens of the sequence are looked up earlier in the same sequence (text repeats:
//! quoted code, names, lists), and the tokens that followed them there become a **draft**. The
//! draft's tokens are fed as further decode rows of the same batch, each at the next position.
//! Row `i` of the chain says which token really follows the first `i` draft tokens, so the
//! draft is right up to the first row whose token differs from the next draft token. Those
//! tokens are committed and delivered, and the rest is rolled back out of the cache
//! (`KvCache::rollback`). A chain of `k` draft rows can deliver up to `k + 1` tokens from one
//! batch.
//!
//! Every token is still chosen by the model from the same logits and the same draw, so the
//! output is the same with speculation on or off. A sequence whose drafts are mostly rejected
//! stops drafting for a while.
//!
//! # Models with recurrent state
//!
//! A model whose layers keep a recurrent state (Qwen4's delta-net layers) needs one of the
//! backend's state slots for every sequence that computes
//! ([`with_state_slots`](Scheduler::with_state_slots)). A sequence takes a free slot when it
//! starts to run and gives it back when it ends, is preempted or starts again; its first row,
//! at position 0, starts the slot afresh. A state cannot be resumed from cached blocks or cut
//! back like the KV cache, so for such a model prefix sharing (matching cached blocks at
//! admission, and waiting for another sequence's prefix) and speculation are switched off,
//! each with a warning; a preempted sequence computes its whole state again.
//!
//! # No allocation while decoding
//!
//! Every table here is sized in [`Scheduler::new`], and a request brings its own buffers
//! (`GenerationRequest::new`). `build` and `complete` allocate nothing unless a batch fails.

use crate::request::{Failure, FinishReason, GenerationRequest, Sampling, StreamEvent, Usage};
use engine_core::{EngineConfig, EngineError, Result, SpeculationConfig};
use engine_kv::{KvCache, SeqId, SeqStatus, Tier0Store};
use engine_proto::{ExecutionBatch, ExecutionResult};
use std::sync::atomic::Ordering;

/// How the token of one decode row is chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowSampling {
    pub temperature: f32,
    pub top_p: f32,
    /// A number in `[0, 1)` fixed by the request's seed and the token's position: the row's one
    /// random choice.
    pub draw: f32,
}

/// One batch on its way to the backend and back. Jobs are made once and reused.
pub struct Job {
    pub batch: ExecutionBatch,
    /// One entry per decode row, in row order.
    pub sampling: Vec<RowSampling>,
    /// Filled by whoever runs the batch: the token of each decode row.
    pub result: ExecutionResult,
    /// Set by whoever runs the batch, if it failed.
    pub error: Option<EngineError>,
}

impl Job {
    /// A job with room for the largest batch `cfg` allows.
    pub fn new(cfg: &EngineConfig) -> Job {
        let rows = cfg.max_batch_rows as usize;
        let blocks = cfg.max_context.div_ceil(cfg.kv_block_tokens) as usize;
        Job {
            batch: ExecutionBatch::with_capacity(
                cfg.max_batch_tokens as usize,
                rows,
                rows * blocks,
            ),
            sampling: Vec::with_capacity(rows),
            result: ExecutionResult::with_capacity(rows),
            error: None,
        }
    }

    fn clear(&mut self) {
        self.batch.clear();
        self.sampling.clear();
        self.result.clear();
        self.error = None;
    }
}

/// Counters since the scheduler was created.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    pub submitted: u64,
    /// Requests that ended with `Stop` or `Length`.
    pub completed: u64,
    pub cancelled: u64,
    pub failed: u64,
    pub batches: u64,
    pub failed_batches: u64,
    /// Prompt tokens computed (prefill rows).
    pub prefill_tokens: u64,
    /// Decode rows computed.
    pub decode_tokens: u64,
    /// Tokens delivered to streams.
    pub generated_tokens: u64,
    /// Prompt tokens that were not computed because their blocks were cached.
    pub cached_prompt_tokens: u64,
    /// Requests held back until a running sequence had sealed blocks they share.
    pub waited_for_prefix: u64,
    /// Sequences begun ahead of their turn to compute.
    pub begun_ahead: u64,
    /// Draft tokens fed as extra decode rows.
    pub drafted_tokens: u64,
    /// Draft tokens the model agreed with.
    pub accepted_draft_tokens: u64,
    /// Times a sequence stopped drafting because too few of its draft tokens were accepted.
    pub speculation_pauses: u64,
    pub preemptions: u64,
    /// Sequences started again because a block could not be read back from NVMe.
    pub restarts: u64,
    pub io_errors: u64,
    /// Recurrent-state slots of the backend (0 for a model without recurrent state).
    pub state_slots: u32,
    /// State slots held by running sequences now.
    pub state_slots_used: u32,
    /// Prefix sharing is off: the model has recurrent state.
    pub prefix_sharing_off: bool,
    /// Speculation is off although asked for: the model has recurrent state.
    pub speculation_off: bool,
}

struct Slot {
    req: Option<GenerationRequest>,
    seq: Option<SeqId>,
    /// One of the `max_running` sequences that take part in batches.
    running: bool,
    /// Has rows in the batch in flight.
    busy: bool,
    /// Tokens whose keys and values are committed in the cache.
    fed: usize,
    arrival: u64,
    emitted: u32,
    cached_tokens: u32,
    begun_before: bool,
    /// The sequence this request waits for: its slot, its arrival number, and how many tokens
    /// it must have fed before this request is begun.
    follow: Option<(u32, u64, usize)>,
    /// Events were pushed since the stream's reader was last woken.
    notify: bool,
    /// Has draft rows in the batch in flight.
    drafting: bool,
    /// While a batch's rows are applied: the token the model chose after the last row of this
    /// request that counted. The next draft row counts only if it was fed that token.
    chain: Option<u32>,
    /// Draft tokens fed and accepted since acceptance was last judged.
    window_drafted: u32,
    window_accepted: u32,
    /// No drafts until this many tokens have been delivered.
    draft_again_at: u32,
    /// The backend's recurrent-state slot this running sequence holds, for a model with
    /// recurrent state.
    state: Option<u32>,
}

impl Slot {
    fn empty() -> Slot {
        Slot {
            req: None,
            seq: None,
            running: false,
            busy: false,
            fed: 0,
            arrival: 0,
            emitted: 0,
            cached_tokens: 0,
            begun_before: false,
            follow: None,
            notify: false,
            drafting: false,
            chain: None,
            window_drafted: 0,
            window_accepted: 0,
            draft_again_at: 0,
            state: None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowKind {
    /// Prompt tokens: nothing comes back.
    Prefill,
    /// The sequence's last known token: the next one comes back.
    Decode,
    /// A guessed token (the value), fed after the row before it of the same sequence.
    Draft(u32),
}

/// A row decided on while planning a batch.
#[derive(Clone, Copy)]
struct Planned {
    slot: u32,
    /// Position of the row's first token.
    first: u32,
    n: u32,
    kind: RowKind,
    /// Where the row's KV slots start in `kv_slots`.
    at: u32,
}

/// A row of the batch in flight.
#[derive(Clone, Copy)]
struct FlightRow {
    slot: u32,
    n: u32,
    kind: RowKind,
}

/// Draft tokens after which a sequence's acceptance is judged.
const DRAFT_WINDOW: u32 = 16;
/// Tokens a sequence produces without drafts after its acceptance was found too low.
const DRAFT_PAUSE: u32 = 32;

/// A draft for the tokens that follow `tokens`: what followed the most recent earlier
/// occurrence of its last `ngram` tokens, at most `max` tokens. The most recent occurrence
/// that has `max` tokens after it is taken; if none has that many, the one with the most.
pub(crate) fn draft_for(tokens: &[u32], ngram: usize, max: usize) -> &[u32] {
    let len = tokens.len();
    if ngram == 0 || max == 0 || len <= ngram {
        return &[];
    }
    let key = &tokens[len - ngram..];
    let last = key[ngram - 1];
    let mut longest: &[u32] = &[];
    // `end` is where an earlier occurrence ends and what followed it begins. Going back, each
    // occurrence has more after it than the one before.
    for end in (ngram..len).rev() {
        if tokens[end - 1] != last || tokens[end - ngram..end] != *key {
            continue;
        }
        if len - end >= max {
            return &tokens[end..end + max];
        }
        longest = &tokens[end..];
    }
    longest
}

pub struct Scheduler<T: Tier0Store> {
    cache: KvCache<T>,
    block_tokens: usize,
    max_prefill_chunk: usize,
    max_batch_tokens: usize,
    max_batch_rows: usize,
    max_context: usize,
    max_running: usize,
    max_begun: usize,
    vocab: u32,
    eos: Vec<u32>,
    speculation: SpeculationConfig,
    slots: Box<[Slot]>,
    free: Vec<u32>,
    /// Live slots in arrival order.
    order: Vec<u32>,
    next_arrival: u64,
    next_batch: u64,
    /// The id of the batch in flight.
    in_flight: Option<u64>,
    flight: Vec<FlightRow>,
    planned: Vec<Planned>,
    /// KV slots of the batch being planned, one per token.
    kv_slots: Vec<u32>,
    /// Requests to end once the loop that found them is over.
    doomed: Vec<(u32, FinishReason)>,
    /// Where the decode rows of the next batch start in `order`, so that when rows run short
    /// the same sequences do not go without every time.
    rotate: usize,
    /// Set by a preemption: nothing is begun until a sequence finishes, or the preempted one
    /// would take its blocks straight back.
    hold_admission: bool,
    /// The backend's recurrent-state slots no running sequence holds; empty, with
    /// `stats.state_slots` 0, for a model without recurrent state.
    free_states: Vec<u32>,
    /// Cached prefixes are matched at admission (off for a model with recurrent state).
    prefix_sharing: bool,
    stats: SchedulerStats,
}

fn internal(what: &str) -> EngineError {
    EngineError::Backend {
        backend: "scheduler",
        reason: format!("internal error: {what}"),
    }
}

/// A number in `[0, 1)` that depends only on `seed` and `position` (splitmix64).
pub(crate) fn draw(seed: u64, position: u64) -> f32 {
    let mut z = seed
        .wrapping_add(position.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}

fn row_sampling(sampling: Sampling, position: usize) -> RowSampling {
    RowSampling {
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        draw: sampling.draw(position as u64),
    }
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl<T: Tier0Store> Scheduler<T> {
    /// A scheduler over `cache` for a model with `vocab` tokens, of which `eos` end a sequence.
    /// The cache must have been built for `cfg`: see [`kv_limits`](Self::kv_limits).
    pub fn new(cfg: &EngineConfig, cache: KvCache<T>, vocab: u32, eos: &[u32]) -> Result<Self> {
        cfg.validate()?;
        let (max_sequences, max_blocks_per_seq, max_unsealed_tokens) = Self::kv_limits(cfg);
        let kv = cache.config();
        if cache.block_tokens() != cfg.kv_block_tokens
            || kv.max_sequences < max_sequences
            || kv.max_blocks_per_seq < max_blocks_per_seq
            || kv.max_unsealed_tokens < max_unsealed_tokens
        {
            return Err(EngineError::Config(format!(
                "the KV cache (blocks of {} tokens, {} sequences, {} blocks per sequence, {} \
                 unsealed tokens) is too small for this configuration, which needs blocks of {} \
                 tokens, {max_sequences} sequences, {max_blocks_per_seq} blocks per sequence and \
                 {max_unsealed_tokens} unsealed tokens",
                cache.block_tokens(),
                kv.max_sequences,
                kv.max_blocks_per_seq,
                kv.max_unsealed_tokens,
                cfg.kv_block_tokens,
            )));
        }
        if vocab == 0 {
            return Err(EngineError::Config("the vocabulary is empty".to_owned()));
        }
        let max_begun = (cfg.max_running + cfg.admission_lookahead) as usize;
        let slots = cfg.max_queued as usize + max_begun;
        Ok(Scheduler {
            cache,
            block_tokens: cfg.kv_block_tokens as usize,
            max_prefill_chunk: cfg.max_prefill_chunk as usize,
            max_batch_tokens: cfg.max_batch_tokens as usize,
            max_batch_rows: cfg.max_batch_rows as usize,
            max_context: cfg.max_context as usize,
            max_running: cfg.max_running as usize,
            max_begun,
            vocab,
            eos: eos.to_vec(),
            speculation: cfg.speculation,
            slots: (0..slots).map(|_| Slot::empty()).collect(),
            free: (0..slots as u32).rev().collect(),
            order: Vec::with_capacity(slots),
            next_arrival: 0,
            next_batch: 1,
            in_flight: None,
            flight: Vec::with_capacity(cfg.max_batch_rows as usize),
            planned: Vec::with_capacity(cfg.max_batch_rows as usize),
            kv_slots: vec![0; cfg.max_batch_tokens as usize],
            doomed: Vec::with_capacity(slots),
            rotate: 0,
            hold_admission: false,
            free_states: Vec::new(),
            prefix_sharing: true,
            stats: SchedulerStats::default(),
        })
    }

    /// For a model with recurrent state: the backend keeps `slots` states
    /// (`BackendOptions::state_slots`), at least one per running sequence. Switches prefix
    /// sharing and speculation off, with a warning each (see the module documentation).
    /// `slots` 0 changes nothing.
    pub fn with_state_slots(mut self, slots: u32) -> Result<Self> {
        if slots == 0 {
            return Ok(self);
        }
        if (slots as usize) < self.max_running {
            return Err(EngineError::Config(format!(
                "{slots} recurrent-state slots for {} running sequences: each needs one",
                self.max_running
            )));
        }
        self.free_states = (0..slots).rev().collect();
        self.stats.state_slots = slots;
        self.prefix_sharing = false;
        self.stats.prefix_sharing_off = true;
        tracing::warn!(
            "the model keeps a recurrent state, which cannot resume from cached blocks: prefix \
             sharing is off, and every prompt is computed in full"
        );
        if self.speculation.enabled {
            self.speculation.enabled = false;
            self.stats.speculation_off = true;
            tracing::warn!(
                "the model keeps a recurrent state, which cannot be rolled back: speculation \
                 is off"
            );
        }
        Ok(self)
    }

    /// Gives back the recurrent-state slot request `s` holds, if any.
    fn release_state(&mut self, s: usize) {
        if let Some(state) = self.slots[s].state.take() {
            self.free_states.push(state);
        }
    }

    /// What `KvConfig` must allow for `cfg`: `(max_sequences, max_blocks_per_seq,
    /// max_unsealed_tokens)`.
    pub fn kv_limits(cfg: &EngineConfig) -> (u32, u32, u32) {
        (
            cfg.max_running + cfg.admission_lookahead,
            cfg.max_context.div_ceil(cfg.kv_block_tokens),
            // A sequence's unsealed tokens: up to a block less one already there, then the
            // largest chunk, the prompt's last token and a draft.
            cfg.kv_block_tokens + cfg.max_prefill_chunk + 1 + cfg.speculation.max_draft,
        )
    }

    pub fn cache(&self) -> &KvCache<T> {
        &self.cache
    }

    pub fn stats(&self) -> SchedulerStats {
        let mut stats = self.stats;
        stats.state_slots_used = stats.state_slots - self.free_states.len() as u32;
        stats
    }

    /// The number of tokens the model has.
    pub fn vocab(&self) -> u32 {
        self.vocab
    }

    /// Requests not yet finished.
    pub fn live(&self) -> usize {
        self.order.len()
    }

    /// Requests waiting to be begun.
    pub fn queued(&self) -> usize {
        self.order
            .iter()
            .filter(|&&s| self.slots[s as usize].seq.is_none())
            .count()
    }

    /// Whether another request can be submitted.
    pub fn has_room(&self) -> bool {
        !self.free.is_empty()
    }

    /// Whether a batch is being computed (`build` returned true and `complete` has not been
    /// called for it).
    pub fn in_flight(&self) -> bool {
        self.in_flight.is_some()
    }

    /// Whether the cache is reading or writing NVMe. When `build` has nothing to compute and
    /// this is true, try again shortly.
    pub fn io_pending(&self) -> bool {
        self.cache.usage().io_pending > 0
    }

    /// Queues a request. An error means it was not taken (and is dropped): the prompt does not
    /// fit the context, names a token the model does not have, or the queue is full.
    pub fn submit(&mut self, request: GenerationRequest) -> Result<()> {
        if request.tokens.len() >= self.max_context {
            return Err(EngineError::Config(format!(
                "a prompt of {} tokens leaves no room for output in a context of {}",
                request.tokens.len(),
                self.max_context
            )));
        }
        if let Some(id) = request.tokens.iter().find(|&&id| id >= self.vocab) {
            return Err(EngineError::Protocol(format!(
                "the prompt holds token id {id}, the vocabulary has {} entries",
                self.vocab
            )));
        }
        let Some(s) = self.free.pop() else {
            return Err(EngineError::KvExhausted {
                tier: "request queue",
                needed: 1,
                free: 0,
            });
        };
        let slot = &mut self.slots[s as usize];
        *slot = Slot::empty();
        slot.arrival = self.next_arrival;
        slot.req = Some(request);
        self.next_arrival += 1;
        self.order.push(s);
        self.stats.submitted += 1;
        Ok(())
    }

    /// Collects finished NVMe transfers and begins waiting requests. Safe to call while a batch
    /// is in flight: it touches no block of a sequence that has rows in that batch.
    pub fn poll(&mut self) {
        if let Err(e) = self.cache.poll_io() {
            self.io_error(&e);
        }
        self.admit();
    }

    /// Fills `job` with the next batch. Returns false if there is nothing to compute right now:
    /// no requests, or all of them wait for NVMe (see [`io_pending`](Self::io_pending)).
    ///
    /// An error means the scheduler's bookkeeping can no longer be trusted; the caller should
    /// [`shutdown`](Self::shutdown).
    pub fn build(&mut self, job: &mut Job) -> Result<bool> {
        if self.in_flight.is_some() {
            return Err(EngineError::Protocol(
                "build called while a batch is in flight".to_owned(),
            ));
        }
        self.cache.advance_tick();
        let preempt_needed = match self.cache.maintain() {
            Ok(report) => report.preempt_needed,
            Err(e) => {
                self.io_error(&e);
                false
            }
        };
        self.reap_cancelled();
        if preempt_needed {
            self.preempt_youngest();
        }
        self.admit();
        loop {
            let starved = self.plan(job)?;
            if !self.flight.is_empty() {
                break;
            }
            if !starved || self.io_pending() {
                return Ok(false);
            }
            // Tier 0 is full of pinned blocks and nothing is on its way out.
            if !self.preempt_youngest() {
                let lone = self
                    .order
                    .iter()
                    .copied()
                    .find(|&s| self.slots[s as usize].seq.is_some());
                match lone {
                    Some(s) => {
                        tracing::warn!(
                            "a request does not fit the KV cache even alone and is failed"
                        );
                        self.finish(s as usize, FinishReason::Failed(Failure::CacheTooSmall));
                        self.admit();
                    }
                    None => return Ok(false),
                }
            }
        }
        for row in &self.flight {
            self.slots[row.slot as usize].busy = true;
        }
        self.in_flight = Some(job.batch.batch_id);
        self.stats.batches += 1;
        Ok(true)
    }

    /// Applies the result of the batch [`build`](Self::build) last filled: commits what was
    /// computed, delivers the new tokens and ends the requests that are done. If `job.error` is
    /// set, or the result does not answer the batch, every request in the batch is failed.
    ///
    /// An error means the scheduler's bookkeeping can no longer be trusted; the caller should
    /// [`shutdown`](Self::shutdown).
    pub fn complete(&mut self, job: &Job) -> Result<()> {
        let Some(id) = self.in_flight.take() else {
            return Err(EngineError::Protocol(
                "complete called with no batch in flight".to_owned(),
            ));
        };
        if job.batch.batch_id != id {
            self.in_flight = Some(id);
            return Err(EngineError::Protocol(format!(
                "batch {id} is in flight, the job holds batch {}",
                job.batch.batch_id
            )));
        }
        for row in &self.flight {
            self.slots[row.slot as usize].busy = false;
        }
        let failure = match &job.error {
            Some(e) => Some(e.to_string()),
            None => job
                .result
                .validate_for(&job.batch)
                .err()
                .map(|e| e.to_string()),
        };
        if let Some(reason) = failure {
            tracing::error!(
                batch = id,
                "the batch failed, and with it its requests: {reason}"
            );
            self.stats.failed_batches += 1;
            for i in 0..self.flight.len() {
                let s = self.flight[i].slot as usize;
                self.finish(s, FinishReason::Failed(Failure::Engine));
            }
            self.flight.clear();
            return Ok(());
        }

        let mut decoded = 0usize;
        for i in 0..self.flight.len() {
            let row = self.flight[i];
            let s = row.slot as usize;
            let token = if row.kind == RowKind::Prefill {
                None
            } else {
                decoded += 1;
                Some(job.result.sampled_tokens[decoded - 1].1)
            };
            if let RowKind::Draft(_) = row.kind {
                self.stats.drafted_tokens += 1;
            }
            // An earlier row of this batch may have ended the request.
            let (Some(seq), true) = (self.slots[s].seq, self.slots[s].req.is_some()) else {
                continue;
            };
            if let RowKind::Draft(guess) = row.kind {
                self.slots[s].window_drafted += 1;
                // The row counts only if it was fed the token the model chose before it.
                if self.slots[s].chain.take() != Some(guess) {
                    continue;
                }
                self.slots[s].window_accepted += 1;
                self.stats.accepted_draft_tokens += 1;
            }
            self.cache.commit(seq, row.n as usize)?;
            self.slots[s].fed += row.n as usize;
            match token {
                None => self.stats.prefill_tokens += u64::from(row.n),
                Some(token) => {
                    self.stats.decode_tokens += 1;
                    self.emit(s, token);
                    // `emit` may have ended the request, which clears its slot.
                    if self.slots[s].req.is_some() {
                        self.slots[s].chain = Some(token);
                    }
                }
            }
        }
        // What was drafted and not accepted leaves the cache.
        for i in 0..self.flight.len() {
            let s = self.flight[i].slot as usize;
            let slot = &mut self.slots[s];
            slot.chain = None;
            if !std::mem::take(&mut slot.drafting) {
                continue;
            }
            let Some(seq) = slot.seq else {
                continue;
            };
            if slot.window_drafted >= DRAFT_WINDOW {
                let wanted = u32::from(self.speculation.min_acceptance_pct) * slot.window_drafted;
                if slot.window_accepted * 100 < wanted {
                    slot.draft_again_at = slot.emitted + DRAFT_PAUSE;
                    self.stats.speculation_pauses += 1;
                }
                slot.window_drafted = 0;
                slot.window_accepted = 0;
            }
            self.cache.rollback(seq)?;
        }
        for i in 0..self.flight.len() {
            let slot = &mut self.slots[self.flight[i].slot as usize];
            if std::mem::take(&mut slot.notify) {
                if let Some(wake) = slot.req.as_ref().and_then(|r| r.wake.as_ref()) {
                    wake();
                }
            }
        }
        self.flight.clear();
        Ok(())
    }

    /// Ends every request with [`Failure::Shutdown`] and releases its blocks.
    ///
    /// The backend must not be computing a batch: releasing a sequence lets the cache reuse
    /// the blocks that batch reads and writes. A batch that was built and never run, or whose
    /// result is no longer wanted, is simply forgotten.
    pub fn shutdown(&mut self) {
        self.in_flight = None;
        self.flight.clear();
        while let Some(&s) = self.order.first() {
            self.slots[s as usize].busy = false;
            self.finish(s as usize, FinishReason::Failed(Failure::Shutdown));
        }
    }

    /// Gives the cache back, for whoever wants to inspect or drop it after a shutdown.
    pub fn into_cache(mut self) -> KvCache<T> {
        self.shutdown();
        self.cache
    }

    fn io_error(&mut self, e: &EngineError) {
        self.stats.io_errors += 1;
        tracing::warn!("KV cache I/O: {e}");
    }

    /// Delivers a new token of request `s`, or ends the request if the token says so.
    fn emit(&mut self, s: usize, token: u32) {
        if self.eos.contains(&token) {
            self.finish(s, FinishReason::Stop);
            return;
        }
        let slot = &mut self.slots[s];
        let Some(req) = slot.req.as_mut() else {
            return;
        };
        if token >= self.vocab || req.tokens.len() == req.tokens.capacity() {
            tracing::error!(token, "a decode row produced a token that cannot be kept");
            self.finish(s, FinishReason::Failed(Failure::Engine));
            return;
        }
        req.tokens.push(token);
        slot.emitted += 1;
        slot.notify = true;
        self.stats.generated_tokens += 1;
        if req.events.push(StreamEvent::Token(token)).is_err() {
            tracing::error!("a token stream was full, which its size rules out");
            self.finish(s, FinishReason::Failed(Failure::Engine));
            return;
        }
        if slot.emitted >= req.max_tokens || req.tokens.len() >= self.max_context {
            self.finish(s, FinishReason::Length);
        }
    }

    /// Ends request `s`: releases its sequence, sends the final event and frees the slot.
    fn finish(&mut self, s: usize, reason: FinishReason) {
        let slot = &mut self.slots[s];
        let Some(mut req) = slot.req.take() else {
            return;
        };
        if let Some(state) = slot.state.take() {
            self.free_states.push(state);
        }
        if let Some(seq) = slot.seq.take() {
            if let Err(e) = self.cache.release(seq) {
                tracing::error!("releasing a finished sequence: {e}");
            }
        }
        let usage = Usage {
            prompt_tokens: req.prompt_len,
            cached_tokens: slot.cached_tokens,
            completion_tokens: slot.emitted,
        };
        if req
            .events
            .push(StreamEvent::Done { reason, usage })
            .is_err()
        {
            tracing::error!("a token stream was full, which its size rules out");
        }
        if let Some(wake) = &req.wake {
            wake();
        }
        *slot = Slot::empty();
        self.order.retain(|&x| x as usize != s);
        self.free.push(s as u32);
        self.hold_admission = false;
        match reason {
            FinishReason::Stop | FinishReason::Length => self.stats.completed += 1,
            FinishReason::Cancelled => self.stats.cancelled += 1,
            FinishReason::Failed(_) => self.stats.failed += 1,
        }
    }

    fn finish_doomed(&mut self) {
        while let Some((s, reason)) = self.doomed.pop() {
            self.finish(s as usize, reason);
        }
    }

    /// Ends the requests whose caller cancelled them or dropped their stream.
    fn reap_cancelled(&mut self) {
        let mut i = 0;
        while i < self.order.len() {
            let s = self.order[i] as usize;
            let gone = self.slots[s]
                .req
                .as_ref()
                .is_none_or(|r| r.cancel.load(Ordering::Acquire) || r.events.is_closed());
            if gone {
                self.finish(s, FinishReason::Cancelled);
            } else {
                i += 1;
            }
        }
    }

    /// Releases the youngest begun sequence, to be begun again later. Returns false if there are
    /// not two begun sequences: preempting the only one would free nothing it does not need.
    fn preempt_youngest(&mut self) -> bool {
        let mut begun = self
            .order
            .iter()
            .rev()
            .copied()
            .filter(|&s| self.slots[s as usize].seq.is_some());
        let (Some(youngest), Some(_)) = (begun.next(), begun.next()) else {
            return false;
        };
        self.unbegin(youngest as usize);
        self.hold_admission = true;
        self.stats.preemptions += 1;
        true
    }

    /// Releases request `s`'s sequence and puts the request back among the queued.
    fn unbegin(&mut self, s: usize) {
        // Begun again, the sequence starts from position 0 with whichever state slot is free.
        self.release_state(s);
        let slot = &mut self.slots[s];
        if let Some(seq) = slot.seq.take() {
            if let Err(e) = self.cache.release(seq) {
                tracing::error!("releasing a preempted sequence: {e}");
            }
        }
        slot.running = false;
        slot.fed = 0;
        slot.follow = None;
    }

    /// Whether request `s` should wait before it is begun: a begun sequence is still computing
    /// tokens that `s` starts with, and will leave them in the cache as sealed blocks.
    fn must_follow(&mut self, s: usize) -> bool {
        if !self.prefix_sharing {
            return false;
        }
        if let Some((leader, arrival, need)) = self.slots[s].follow {
            let l = &self.slots[leader as usize];
            if l.req.is_some() && l.arrival == arrival && l.seq.is_some() && l.fed < need {
                return true;
            }
            self.slots[s].follow = None;
        }
        let b = self.block_tokens;
        let Some(mine) = self.slots[s].req.as_ref().map(|r| &r.tokens[..]) else {
            return false;
        };
        // Whole blocks of this request that a cached block could stand in for: its last token
        // is always computed.
        let limit = (mine.len() - 1) / b * b;
        let mut best: Option<(u32, u64, usize)> = None;
        for &o in &self.order {
            let other = &self.slots[o as usize];
            let (Some(_), Some(theirs)) = (other.seq, other.req.as_ref()) else {
                continue;
            };
            if o as usize == s || other.fed >= limit {
                continue;
            }
            let need = common_prefix(&mine[..limit], &theirs.tokens) / b * b;
            if need > other.fed && best.is_none_or(|(_, _, most)| need > most) {
                best = Some((o, other.arrival, need));
            }
        }
        if best.is_some() {
            self.slots[s].follow = best;
            self.stats.waited_for_prefix += 1;
        }
        best.is_some()
    }

    /// Begins queued requests, oldest first, up to `max_running + admission_lookahead` begun
    /// sequences, and lets the oldest begun ones compute.
    fn admit(&mut self) {
        let mut begun = self.slots.iter().filter(|s| s.seq.is_some()).count();
        let mut running = self.slots.iter().filter(|s| s.running).count();
        let held = self.hold_admission && begun > 0;
        let mut i = 0;
        while !held && i < self.order.len() && begun < self.max_begun {
            let s = self.order[i] as usize;
            i += 1;
            if self.slots[s].seq.is_some() || self.must_follow(s) {
                continue;
            }
            let Some(req) = self.slots[s].req.as_ref() else {
                continue;
            };
            // Without prefix sharing nothing cached is matched: the sequence starts at 0.
            let prompt: &[u32] = if self.prefix_sharing {
                &req.tokens
            } else {
                &[]
            };
            match self.cache.begin_sequence(prompt) {
                Ok((seq, matched)) => {
                    let slot = &mut self.slots[s];
                    slot.seq = Some(seq);
                    slot.fed = matched;
                    if !std::mem::replace(&mut slot.begun_before, true) {
                        slot.cached_tokens = matched.min(req_prompt_len(slot)) as u32;
                        self.stats.cached_prompt_tokens += u64::from(slot.cached_tokens);
                    }
                    begun += 1;
                    // The oldest `max_running` begun sequences compute; this one is beyond
                    // them.
                    if begun > self.max_running {
                        self.stats.begun_ahead += 1;
                    }
                }
                // No free sequence or no room in tier 0: the request stays queued.
                Err(EngineError::KvExhausted { .. }) => break,
                Err(e) => {
                    tracing::error!("beginning a sequence: {e}");
                    self.finish(s, FinishReason::Failed(Failure::Engine));
                    i -= 1;
                }
            }
        }
        for &s in &self.order {
            if running >= self.max_running {
                break;
            }
            let slot = &mut self.slots[s as usize];
            if slot.seq.is_some() && !slot.running {
                if self.stats.state_slots > 0 {
                    // There are as many state slots as running sequences, so one is free.
                    let Some(state) = self.free_states.pop() else {
                        tracing::error!("no free recurrent-state slot for a running sequence");
                        break;
                    };
                    slot.state = Some(state);
                }
                slot.running = true;
                running += 1;
            }
        }
    }

    /// Whether running request `s` can take part in a batch now. A sequence whose blocks are
    /// still coming back from NVMe cannot; one whose block could not be read is begun again.
    fn ready(&mut self, s: usize) -> bool {
        let slot = &self.slots[s];
        let (Some(seq), true) = (slot.seq, slot.running) else {
            return false;
        };
        match self.cache.status(seq) {
            Ok(SeqStatus::Ready) => true,
            Ok(SeqStatus::Restoring) => false,
            Ok(SeqStatus::Failed) => {
                tracing::warn!("a block could not be read back; its sequence starts again");
                self.unbegin(s);
                self.stats.restarts += 1;
                false
            }
            Err(e) => {
                tracing::error!("status of a sequence: {e}");
                self.doomed
                    .push((s as u32, FinishReason::Failed(Failure::Engine)));
                false
            }
        }
    }

    /// Chooses the rows of the next batch, reserves their KV slots and writes the batch into
    /// `job`. The rows are in `self.flight`. Returns whether a sequence had to sit out because
    /// tier 0 could not give it blocks.
    fn plan(&mut self, job: &mut Job) -> Result<bool> {
        job.clear();
        job.batch.batch_id = self.next_batch;
        self.next_batch += 1;
        self.flight.clear();
        self.planned.clear();
        let mut tokens_left = self.max_batch_tokens;
        let mut rows_left = self.max_batch_rows;
        let mut at = 0usize;
        let mut starved = false;

        // One token of every decoding sequence.
        let live = self.order.len();
        for k in 0..live {
            if rows_left == 0 || tokens_left == 0 {
                break;
            }
            let s = self.order[(k + self.rotate) % live] as usize;
            if !self.ready(s) {
                continue;
            }
            let slot = &self.slots[s];
            let (Some(seq), Some(req)) = (slot.seq, slot.req.as_ref()) else {
                continue;
            };
            if slot.fed + 1 != req.tokens.len() {
                continue;
            }
            let fed = slot.fed;
            match self
                .cache
                .append(seq, &req.tokens[fed..], &mut self.kv_slots[at..at + 1])
            {
                Ok(()) => {
                    self.planned.push(Planned {
                        slot: s as u32,
                        first: fed as u32,
                        n: 1,
                        kind: RowKind::Decode,
                        at: at as u32,
                    });
                    at += 1;
                    tokens_left -= 1;
                    rows_left -= 1;
                }
                Err(EngineError::KvExhausted { .. }) => starved = true,
                Err(e) => {
                    tracing::error!("reserving KV slots: {e}");
                    self.doomed
                        .push((s as u32, FinishReason::Failed(Failure::Engine)));
                }
            }
        }

        // A chunk of every prefilling sequence, oldest first, while the batch has room.
        for k in 0..live {
            if rows_left == 0 || tokens_left == 0 {
                break;
            }
            let s = self.order[k] as usize;
            if !self.ready(s) {
                continue;
            }
            let slot = &self.slots[s];
            let (Some(seq), Some(req)) = (slot.seq, slot.req.as_ref()) else {
                continue;
            };
            let fed = slot.fed;
            let remaining = req.tokens.len() - 1 - fed;
            if remaining == 0 {
                continue;
            }
            let mut n = remaining.min(self.max_prefill_chunk).min(tokens_left);
            loop {
                // The prompt's last token rides along as a decode row when the chunk ends the
                // prompt and the batch has room.
                let with_last = n == remaining && tokens_left > n && rows_left >= 2;
                let total = n + usize::from(with_last);
                match self.cache.append(
                    seq,
                    &req.tokens[fed..fed + total],
                    &mut self.kv_slots[at..at + total],
                ) {
                    Ok(()) => {
                        self.planned.push(Planned {
                            slot: s as u32,
                            first: fed as u32,
                            n: n as u32,
                            kind: RowKind::Prefill,
                            at: at as u32,
                        });
                        if with_last {
                            self.planned.push(Planned {
                                slot: s as u32,
                                first: (fed + n) as u32,
                                n: 1,
                                kind: RowKind::Decode,
                                at: (at + n) as u32,
                            });
                        }
                        at += total;
                        tokens_left -= total;
                        rows_left -= 1 + usize::from(with_last);
                        break;
                    }
                    // Not enough free blocks for the whole chunk: a smaller one may fit.
                    Err(EngineError::KvExhausted { .. }) if n > 1 => n /= 2,
                    Err(EngineError::KvExhausted { .. }) => {
                        starved = true;
                        break;
                    }
                    Err(e) => {
                        tracing::error!("reserving KV slots: {e}");
                        self.doomed
                            .push((s as u32, FinishReason::Failed(Failure::Engine)));
                        break;
                    }
                }
            }
        }

        // A request that is being ended takes no part in the batch. Its slots go back with its
        // sequence.
        if !self.doomed.is_empty() {
            let doomed = &self.doomed;
            self.planned
                .retain(|p| !doomed.iter().any(|&(s, _)| s == p.slot));
            self.finish_doomed();
        }

        // Drafts, with the rows and tokens the batch has left.
        if self.speculation.enabled {
            let decoding = self.planned.len();
            for k in 0..decoding {
                let room = rows_left.min(tokens_left);
                if room == 0 {
                    break;
                }
                let p = self.planned[(k + self.rotate) % decoding];
                if p.kind != RowKind::Decode {
                    continue;
                }
                let slot = &mut self.slots[p.slot as usize];
                let (Some(seq), Some(req)) = (slot.seq, slot.req.as_ref()) else {
                    continue;
                };
                if slot.emitted < slot.draft_again_at {
                    continue;
                }
                // A chain of `k` draft rows delivers up to `k + 1` tokens, and the request may
                // have room for fewer.
                let most = (self.speculation.max_draft as usize)
                    .min(room)
                    .min((req.max_tokens - slot.emitted).saturating_sub(1) as usize)
                    .min((self.max_context - req.tokens.len()).saturating_sub(1));
                let mut draft = draft_for(&req.tokens, self.speculation.ngram as usize, most);
                // A token that ends the sequence is never fed.
                if let Some(end) = draft.iter().position(|t| self.eos.contains(t)) {
                    draft = &draft[..end];
                }
                let n = draft.len();
                if n == 0 {
                    continue;
                }
                match self
                    .cache
                    .append(seq, draft, &mut self.kv_slots[at..at + n])
                {
                    Ok(()) => {
                        for (j, &guess) in draft.iter().enumerate() {
                            self.planned.push(Planned {
                                slot: p.slot,
                                first: p.first + 1 + j as u32,
                                n: 1,
                                kind: RowKind::Draft(guess),
                                at: (at + j) as u32,
                            });
                        }
                        slot.drafting = true;
                        at += n;
                        tokens_left -= n;
                        rows_left -= n;
                    }
                    // No blocks to spare: the sequence decodes without a draft.
                    Err(EngineError::KvExhausted { .. }) => {}
                    Err(e) => tracing::error!("reserving KV slots for a draft: {e}"),
                }
            }
        }
        self.rotate = self.rotate.wrapping_add(1);

        // Prefill rows first, then decode rows, each followed by its sequence's draft rows.
        for pass in [RowKind::Prefill, RowKind::Decode] {
            for i in 0..self.planned.len() {
                let p = self.planned[i];
                if p.kind != pass {
                    continue;
                }
                self.write_row(job, p)?;
                if pass == RowKind::Prefill || !self.slots[p.slot as usize].drafting {
                    continue;
                }
                for j in 0..self.planned.len() {
                    let d = self.planned[j];
                    if d.slot == p.slot && matches!(d.kind, RowKind::Draft(_)) {
                        self.write_row(job, d)?;
                    }
                }
            }
        }
        Ok(starved)
    }

    /// Appends a planned row to the batch and to the rows in flight.
    fn write_row(&mut self, job: &mut Job, p: Planned) -> Result<()> {
        let slot = &self.slots[p.slot as usize];
        let (Some(seq), Some(req)) = (slot.seq, slot.req.as_ref()) else {
            return Err(internal("a planned row has no sequence"));
        };
        let (first, n, at) = (p.first as usize, p.n as usize, p.at as usize);
        let guess;
        let tokens = match p.kind {
            RowKind::Draft(token) => {
                guess = [token];
                &guess[..]
            }
            _ => &req.tokens[first..first + n],
        };
        let decode = p.kind != RowKind::Prefill;
        let table = self.cache.block_table(seq)?;
        let kv = &self.kv_slots[at..at + n];
        match (slot.state, self.stats.state_slots > 0) {
            (Some(state), true) => {
                job.batch
                    .push_row_with_state(p.first, tokens, kv, table, decode, state)?;
            }
            (None, false) => job.batch.push_row(p.first, tokens, kv, table, decode)?,
            _ => return Err(internal("a running sequence without its state slot")),
        }
        if decode {
            job.sampling.push(row_sampling(req.sampling, first));
        }
        self.flight.push(FlightRow {
            slot: p.slot,
            n: p.n,
            kind: p.kind,
        });
        Ok(())
    }
}

fn req_prompt_len(slot: &Slot) -> usize {
    slot.req.as_ref().map_or(0, |r| r.prompt_len as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_are_uniform_enough_and_repeatable() {
        let mut buckets = [0u32; 10];
        for position in 0..10_000u64 {
            let x = draw(42, position);
            assert!((0.0..1.0).contains(&x), "{x}");
            assert_eq!(x, draw(42, position));
            buckets[(x * 10.0) as usize] += 1;
        }
        // 1000 expected per bucket.
        assert!(
            buckets.iter().all(|&n| (850..1150).contains(&n)),
            "{buckets:?}"
        );
        // Another seed gives another stream.
        let same = (0..1000u64).filter(|&p| draw(1, p) == draw(2, p)).count();
        assert!(same < 5, "{same}");
    }

    #[test]
    fn a_draft_is_what_followed_the_same_tokens_before() {
        //            0  1  2  3  4  5  6  7  8  9
        let tokens = [5, 6, 7, 8, 9, 1, 5, 6, 7];
        // The last three, 5 6 7, were followed by 8 9 1 5 ...
        assert_eq!(draft_for(&tokens, 3, 2), [8, 9]);
        assert_eq!(draft_for(&tokens, 3, 4), [8, 9, 1, 5]);
        // ... and by no more than what there is.
        assert_eq!(draft_for(&tokens, 3, 50), [8, 9, 1, 5, 6, 7]);
        assert_eq!(draft_for(&tokens, 1, 1), [8]);
        // Never seen before: no draft.
        assert_eq!(draft_for(&[1, 2, 3, 4], 2, 4), [] as [u32; 0]);
        assert_eq!(draft_for(&[1, 2, 3, 1, 3], 2, 4), [] as [u32; 0]);
        // Too short to hold the n-gram twice, and degenerate arguments.
        assert_eq!(draft_for(&[1, 2], 2, 4), [] as [u32; 0]);
        assert_eq!(draft_for(&[], 1, 4), [] as [u32; 0]);
        assert_eq!(draft_for(&tokens, 0, 4), [] as [u32; 0]);
        assert_eq!(draft_for(&tokens, 3, 0), [] as [u32; 0]);
    }

    #[test]
    fn the_most_recent_occurrence_with_a_full_draft_wins() {
        // 1 2 occurs at the start (followed by 3 4 5 ...), again (followed by 9 1 2), and at
        // the end.
        let tokens = [1, 2, 3, 4, 5, 1, 2, 9, 1, 2];
        // One token: the most recent occurrence gives it.
        assert_eq!(draft_for(&tokens, 2, 1), [9]);
        assert_eq!(draft_for(&tokens, 2, 3), [9, 1, 2]);
        // Four tokens: only the first occurrence has that many after it.
        assert_eq!(draft_for(&tokens, 2, 4), [3, 4, 5, 1]);
        // More than any occurrence has: the one with the most after it.
        assert_eq!(draft_for(&tokens, 2, 9), [3, 4, 5, 1, 2, 9, 1, 2]);
        // A run of one token drafts itself, as long as the run was.
        assert_eq!(draft_for(&[7, 7, 7, 7, 7], 2, 2), [7, 7]);
        assert_eq!(draft_for(&[7, 7, 7, 7, 7], 2, 4), [7, 7, 7]);
    }

    #[test]
    fn common_prefixes() {
        assert_eq!(common_prefix(&[1, 2, 3], &[1, 2, 4, 5]), 2);
        assert_eq!(common_prefix(&[1, 2], &[1, 2, 3]), 2);
        assert_eq!(common_prefix(&[], &[1]), 0);
        assert_eq!(common_prefix(&[9], &[1]), 0);
    }
}
