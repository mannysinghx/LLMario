//! Shared by the integration tests: a stand-in for the compute backend, and I/O engine wrappers
//! that hold back or fail transfers.
//!
//! # How KV contents are checked
//!
//! A real model's keys and values at position `i` are a function of tokens `0..=i` and nothing
//! else. [`Sim`] imitates exactly that: the bytes it writes for a token are a pseudo-random
//! stream seeded by a hash of the token's whole prefix (a hash of its own, unrelated to the
//! cache's XXH3). Two sequences therefore have equal bytes in a block if and only if their
//! tokens up to that block are equal, which is the condition under which the cache may share
//! it. [`Sim::verify`] recomputes every committed token's bytes and compares them with what the
//! sequence's block table points at in tier 0. A block shared with the wrong prefix, a tail not
//! copied before a write, or a block that came back from NVMe changed shows up as a mismatch.

#![allow(dead_code)] // each test binary uses a different part of this module

use engine_core::{EngineError, Watermarks};
use engine_kv::io::{IoCompletion, IoEngine, IoEngineKind, IoRequest};
use engine_kv::{HashDomain, HostTier0, KvCache, KvConfig, NO_SLOT, NvmeConfig, SeqId, SeqStatus};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// xorshift64*: deterministic, seedable, good enough to drive tests.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number in `0..bound`.
    pub fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    pub fn token(&mut self) -> u32 {
        (self.next() % 50_000) as u32
    }

    pub fn tokens(&mut self, count: usize) -> Vec<u32> {
        (0..count).map(|_| self.token()).collect()
    }
}

/// The running hash of a token prefix (splitmix64's finaliser over `hash ^ token`).
pub fn prefix_step(hash: u64, token: u32) -> u64 {
    let mut z = (hash ^ u64::from(token)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub const PREFIX_START: u64 = 0xCBF2_9CE4_8422_2325;

/// The "KV data" of a token whose prefix hashes to `seed`.
pub fn kv_bytes(seed: u64, out: &mut [u8]) {
    let mut x = seed | 1;
    for chunk in out.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        chunk.copy_from_slice(&x.to_le_bytes()[..chunk.len()]);
    }
}

#[derive(Debug, Clone)]
pub struct SimOpts {
    pub block_tokens: u32,
    pub block_bytes: usize,
    pub t0_slots: u32,
    /// Tier 0 is host-visible memory (unified) rather than a stand-in for device memory.
    pub unified: bool,
    pub tier1_slots: u32,
    /// 0 = no NVMe tier.
    pub nvme_slots: u32,
    pub direct_io: bool,
    pub engine: IoEngineKind,
    pub io_depth: u32,
    pub max_sequences: u32,
    pub max_blocks_per_seq: u32,
    pub max_unsealed_tokens: u32,
    pub watermarks: Watermarks,
    pub salt: u128,
}

impl Default for SimOpts {
    fn default() -> Self {
        SimOpts {
            block_tokens: 16,
            // Not a multiple of 4 KiB, so that slots have padding (6000 -> 8192).
            block_bytes: 6000,
            t0_slots: 24,
            unified: true,
            tier1_slots: 0,
            nvme_slots: 0,
            direct_io: true,
            engine: IoEngineKind::ThreadPool,
            io_depth: 8,
            max_sequences: 8,
            max_blocks_per_seq: 64,
            max_unsealed_tokens: 1024,
            watermarks: Watermarks::default(),
            salt: HashDomain::SINGLE_USER_SALT,
        }
    }
}

pub struct SimSeq {
    pub id: SeqId,
    /// Every token the sequence holds a slot for.
    pub tokens: Vec<u32>,
    /// `prefix[i]` hashes `tokens[0..=i]`.
    pub prefix: Vec<u64>,
    pub committed: usize,
    /// Tokens the cache already had when the sequence began (0 for a fork).
    pub matched: usize,
    /// Prompt tokens not yet fed.
    pub todo: VecDeque<u32>,
}

pub struct Sim {
    // Declared before the directory, so the cache (and its file) is dropped first.
    pub cache: KvCache<HostTier0>,
    pub seqs: Vec<SimSeq>,
    pub b: usize,
    pub token_bytes: usize,
    dir: Option<tempfile::TempDir>,
}

impl Sim {
    pub fn new(opts: SimOpts) -> Sim {
        Self::with_engine_wrapper(opts, |engine| engine)
    }

    pub fn with_engine_wrapper(
        opts: SimOpts,
        wrap: impl FnOnce(Box<dyn IoEngine>) -> Box<dyn IoEngine>,
    ) -> Sim {
        let dir = (opts.nvme_slots > 0).then(|| tempfile::tempdir().unwrap());
        let tier0 = if opts.unified {
            HostTier0::unified(opts.t0_slots, opts.block_bytes)
        } else {
            HostTier0::discrete(opts.t0_slots, opts.block_bytes)
        }
        .unwrap();
        let cfg = KvConfig {
            block_tokens: opts.block_tokens,
            block_bytes: opts.block_bytes,
            tier1_slots: opts.tier1_slots,
            pin_tier1: false,
            nvme: dir.as_ref().map(|dir| NvmeConfig {
                path: dir.path().join("kv_cache.bin"),
                slots: opts.nvme_slots,
                direct_io: opts.direct_io,
                engine: opts.engine,
                io_depth: opts.io_depth,
                io_threads: 3,
            }),
            max_sequences: opts.max_sequences,
            max_blocks_per_seq: opts.max_blocks_per_seq,
            max_unsealed_tokens: opts.max_unsealed_tokens,
            watermarks: opts.watermarks,
        };
        let domain = HashDomain::new(0x5EED, 3, 0, opts.salt);
        let cache = KvCache::with_engine_wrapper(cfg, domain, tier0, wrap).unwrap();
        Sim {
            cache,
            seqs: Vec::new(),
            b: opts.block_tokens as usize,
            token_bytes: opts.block_bytes / opts.block_tokens as usize,
            dir,
        }
    }

    /// Starts a sequence for `prompt`. The part the cache did not already have waits in `todo`.
    /// Returns the sequence's index in `seqs`.
    pub fn begin(&mut self, prompt: &[u32]) -> Result<usize, EngineError> {
        let (id, matched) = self.cache.begin_sequence(prompt)?;
        assert_eq!(matched % self.b, 0, "a match is a whole number of blocks");
        assert!(
            matched < prompt.len().max(1),
            "one token is always left to compute"
        );
        let mut prefix = Vec::with_capacity(prompt.len());
        let mut hash = PREFIX_START;
        for &token in &prompt[..matched] {
            hash = prefix_step(hash, token);
            prefix.push(hash);
        }
        self.seqs.push(SimSeq {
            id,
            tokens: prompt[..matched].to_vec(),
            prefix,
            committed: matched,
            matched,
            todo: prompt[matched..].iter().copied().collect(),
        });
        Ok(self.seqs.len() - 1)
    }

    /// Reserves slots for `tokens` and "computes" them: writes each token's bytes to its slot.
    /// Does not commit.
    pub fn append(&mut self, i: usize, tokens: &[u32]) -> Result<(), EngineError> {
        let mut slots = vec![0u32; tokens.len()];
        self.cache.append(self.seqs[i].id, tokens, &mut slots)?;
        let mut hash = self.seqs[i].prefix.last().copied().unwrap_or(PREFIX_START);
        for (&token, &slot) in tokens.iter().zip(&slots) {
            hash = prefix_step(hash, token);
            self.seqs[i].tokens.push(token);
            self.seqs[i].prefix.push(hash);
            let (block_slot, offset) = (slot / self.b as u32, slot as usize % self.b);
            let bytes = self.cache.tier0_mut().slot_mut(block_slot);
            kv_bytes(
                hash,
                &mut bytes[offset * self.token_bytes..(offset + 1) * self.token_bytes],
            );
        }
        Ok(())
    }

    pub fn commit(&mut self, i: usize, n: usize) -> Result<(), EngineError> {
        self.cache.commit(self.seqs[i].id, n)?;
        self.seqs[i].committed += n;
        Ok(())
    }

    /// Takes back the tokens of sequence `i` that were appended and not committed. Returns
    /// how many.
    pub fn rollback(&mut self, i: usize) -> Result<usize, EngineError> {
        let dropped = self.cache.rollback(self.seqs[i].id)?;
        let seq = &mut self.seqs[i];
        assert_eq!(dropped, seq.tokens.len() - seq.committed);
        seq.tokens.truncate(seq.committed);
        seq.prefix.truncate(seq.committed);
        Ok(dropped)
    }

    /// `append` then `commit`: what one executed batch does to a sequence.
    pub fn feed(&mut self, i: usize, tokens: &[u32]) -> Result<(), EngineError> {
        self.append(i, tokens)?;
        self.commit(i, tokens.len())
    }

    /// Feeds everything left in `todo`, in chunks of `chunk` tokens.
    pub fn feed_todo(&mut self, i: usize, chunk: usize) -> Result<(), EngineError> {
        while !self.seqs[i].todo.is_empty() {
            let n = chunk.min(self.seqs[i].todo.len());
            let tokens: Vec<u32> = self.seqs[i].todo.iter().take(n).copied().collect();
            self.feed(i, &tokens)?;
            self.seqs[i].todo.drain(..n);
        }
        Ok(())
    }

    /// Begins a sequence for `prompt` and feeds all of it. Returns its index.
    pub fn run(&mut self, prompt: &[u32]) -> usize {
        let i = self.begin(prompt).unwrap();
        self.cache.wait_io().unwrap();
        assert!(self.ready(i));
        self.feed_todo(i, 512).unwrap();
        i
    }

    pub fn fork(&mut self, i: usize) -> Result<usize, EngineError> {
        let id = self.cache.fork(self.seqs[i].id)?;
        let parent = &self.seqs[i];
        self.seqs.push(SimSeq {
            id,
            tokens: parent.tokens.clone(),
            prefix: parent.prefix.clone(),
            committed: parent.committed,
            matched: 0,
            todo: parent.todo.clone(),
        });
        Ok(self.seqs.len() - 1)
    }

    /// Releases sequence `i`. The last sequence takes its index.
    pub fn release(&mut self, i: usize) {
        let seq = self.seqs.swap_remove(i);
        self.cache.release(seq.id).unwrap();
    }

    pub fn release_all(&mut self) {
        while !self.seqs.is_empty() {
            self.release(self.seqs.len() - 1);
        }
    }

    pub fn status(&mut self, i: usize) -> SeqStatus {
        self.cache.status(self.seqs[i].id).unwrap()
    }

    pub fn ready(&mut self, i: usize) -> bool {
        self.status(i) == SeqStatus::Ready
    }

    /// Checks every committed token of a ready sequence against the bytes its block table
    /// points at.
    pub fn verify(&mut self, i: usize) {
        assert!(self.ready(i), "verify needs a ready sequence");
        let seq = &self.seqs[i];
        let table = self.cache.block_table(seq.id).unwrap();
        assert_eq!(
            table.len(),
            seq.tokens.len().div_ceil(self.b),
            "one table entry per block"
        );
        let mut expected = vec![0u8; self.token_bytes];
        for position in 0..seq.committed {
            let slot = table[position / self.b];
            assert_ne!(slot, NO_SLOT, "a ready sequence has a complete block table");
            let offset = position % self.b;
            let actual = &self.cache.tier0().slot(slot)
                [offset * self.token_bytes..(offset + 1) * self.token_bytes];
            kv_bytes(seq.prefix[position], &mut expected);
            assert!(
                actual == expected.as_slice(),
                "sequence {i}: KV bytes of token {position} (block {}, tier-0 slot {slot}) are \
                 not what was computed for its prefix",
                position / self.b
            );
        }
    }

    /// Waits for I/O, then verifies every sequence.
    pub fn verify_all(&mut self) {
        self.cache.wait_io().unwrap();
        for i in 0..self.seqs.len() {
            self.verify(i);
        }
    }

    pub fn audit(&self, context: &str) {
        if let Err(violation) = self.cache.audit() {
            panic!("{context}: {violation}");
        }
    }

    /// The expected contents of the sealed block at index `block` of sequence `i`: `slot_bytes`
    /// long, zero after the block's data.
    pub fn expected_block(&self, i: usize, block: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; self.cache.slot_bytes()];
        for offset in 0..self.b {
            kv_bytes(
                self.seqs[i].prefix[block * self.b + offset],
                &mut bytes[offset * self.token_bytes..(offset + 1) * self.token_bytes],
            );
        }
        bytes
    }

    /// Writes cached blocks out and lets I/O finish, until tier 0 and tier 1 hold no cached
    /// block. Needs watermarks low enough to demote everything (see [`spill_everything`]).
    pub fn drain_ram(&mut self) {
        let config = self.cache.config();
        assert_eq!(config.watermarks, spill_everything());
        let usage = self.cache.usage();
        assert!(
            usage.tier0_slots <= 50 && usage.tier1_slots <= 50,
            "a 2 % high mark means \"any block\" only in tiers of up to 50 slots"
        );
        for _ in 0..10_000 {
            self.cache.maintain().unwrap();
            self.cache.wait_io().unwrap();
            let usage = self.cache.usage();
            if usage.cached[0] == 0 && usage.cached[1] == 0 {
                return;
            }
        }
        panic!("cached blocks did not leave RAM: {:?}", self.cache.usage());
    }
}

/// Watermarks under which `maintain` moves every cached block out of RAM, in tiers of up to 50
/// slots (where 2 % of the tier is less than one block).
pub fn spill_everything() -> Watermarks {
    Watermarks {
        low_pct: 1,
        high_pct: 2,
        critical_pct: 100,
    }
}

/// Switches for [`TestEngine`], shared with the test.
#[derive(Default)]
pub struct Faults {
    /// Fail this many of the next completed writes.
    pub fail_writes: AtomicU32,
    /// Fail this many of the next completed reads.
    pub fail_reads: AtomicU32,
    /// While set, a non-blocking reap reports nothing: transfers stay "in flight".
    pub hold: AtomicBool,
}

/// Wraps a real engine. Transfers really happen; the wrapper only delays their completions or
/// reports them as failed.
pub struct TestEngine {
    inner: Box<dyn IoEngine>,
    faults: Arc<Faults>,
    is_write: Vec<bool>,
    held: Vec<IoCompletion>,
}

impl TestEngine {
    pub fn wrap(inner: Box<dyn IoEngine>, faults: Arc<Faults>) -> Box<dyn IoEngine> {
        let is_write = vec![false; inner.capacity()];
        Box::new(TestEngine {
            inner,
            faults,
            is_write,
            held: Vec::new(),
        })
    }
}

/// Takes one from `counter` if it is not zero. Only the thread that drives the cache calls
/// this, so a load and a store are enough.
fn take_one(counter: &AtomicU32) -> bool {
    let n = counter.load(Ordering::Relaxed);
    if n > 0 {
        counter.store(n - 1, Ordering::Relaxed);
    }
    n > 0
}

impl IoEngine for TestEngine {
    fn name(&self) -> &'static str {
        "test wrapper"
    }

    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    fn in_flight(&self) -> usize {
        self.inner.in_flight() + self.held.len()
    }

    unsafe fn submit(&mut self, req: IoRequest) -> std::io::Result<()> {
        self.is_write[req.id as usize] = req.write;
        // SAFETY: the caller's guarantees are passed on unchanged.
        unsafe { self.inner.submit(req) }
    }

    fn reap(&mut self, wait: bool, out: &mut Vec<IoCompletion>) -> std::io::Result<()> {
        // A blocking reap always delivers, so that `wait_io` (and the cache's drop) can finish
        // even if a test fails while holding transfers.
        let hold = self.faults.hold.load(Ordering::Relaxed) && !wait;
        let mut fresh = Vec::new();
        self.inner.reap(wait && self.held.is_empty(), &mut fresh)?;
        self.held.append(&mut fresh);
        if hold {
            return Ok(());
        }
        for completion in self.held.drain(..) {
            let counter = if self.is_write[completion.id as usize] {
                &self.faults.fail_writes
            } else {
                &self.faults.fail_reads
            };
            let result = if completion.result.is_ok() && take_one(counter) {
                Err(std::io::Error::from_raw_os_error(5)) // EIO
            } else {
                completion.result
            };
            out.push(IoCompletion {
                id: completion.id,
                result,
            });
        }
        Ok(())
    }
}
