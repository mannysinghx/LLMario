# CLAUDE.md — `vortex-engine` (Open-Source Local LLM Inference Engine)

## 1. Project Mission
Build `vortex-engine`, a modular, local-first LLM inference engine in Rust that targets higher throughput and lower latency than `llama.cpp` on multi-agent workloads, long contexts, and Mixture-of-Experts (MoE) models.

**Core Architectural Pillars:**
1. **Decoupled Control & Execution Planes:** Communicate via a lock-free SPSC ring buffer so scheduling never stalls GPU compute.
2. **Content-Addressed 3-Tier Paged KV Cache:** Manage fixed-size token blocks across Tier 0 (VRAM / Apple Unified Memory) → Tier 1 (Pinned Host RAM) → Tier 2 (Direct-I/O NVMe) with zero-copy prefix sharing.
3. **Hardware-Agnostic Compute:** Native **Metal** (Apple Silicon unified memory) and **Vulkan 1.3 Compute** (`ash` + SPIR-V) with a **CPU SIMD** (ARM NEON / AVX-512) reference backend.
4. **Zero Proprietary Dependencies:** Open-source stack only. No CUDA Toolkit lock-in, no closed cloud SDKs, no third-party runtime platforms.

---

## 2. Tech Stack & Approved Crates

| Subsystem | Approved Crates / Tech | Purpose |
| :--- | :--- | :--- |
| **Language** | Rust (2024 Edition) | Memory safety, zero GC pauses |
| **Async / Concurrency** | `tokio` (HTTP server only), `crossbeam`, `parking_lot` | Dedicated OS threads + lock-free rings for engine core |
| **Prefix Hashing** | `xxhash-rust` (`features = ["xxh3"]`) | 128-bit chained KV block hashing |
| **Model Weights** | `memmap2`, `safetensors`, custom GGUF reader | Zero-copy model loading & MoE expert slicing |
| **Tokenization** | `tokenizers` (HuggingFace Rust) | BPE / SentencePiece tokenization |
| **Metal Backend** | `objc2-metal` (macOS) | Unified-memory zero-copy GPU compute |
| **Vulkan Backend** | `ash`, `gpu-allocator` (Linux/Windows) | Cross-vendor GPU compute + explicit transfer queues |
| **NVMe Direct I/O** | `io-uring` (Linux), `libc` (`F_NOCACHE` + `pread`/`pwrite` pool on macOS) | Page-cache-bypassed NVMe streaming |
| **HTTP / Telemetry** | `axum`, `serde`, `serde_json`, `tracing`, `opentelemetry` | OpenAI-compatible HTTP/2 + SSE API & metrics |

---

## 3. Workspace Layout

Maintain strict crate boundaries to keep compilation fast and dependencies acyclic:

```text
vortex-engine/
├── CLAUDE.md
├── Cargo.toml                  # Workspace root
├── crates/
│   ├── engine-core/            # Shared config, EngineError, model arch configs, tokenizer
│   ├── engine-weights/         # Safetensors & GGUF mmap loader, quant packing, MoE slice index
│   ├── engine-kv/              # 64B BlockMeta slab, XXH3-128 prefix tree, Leaf-First LRU, NVMe I/O
│   ├── engine-proto/           # Lock-free SPSC ring buffer, ExecutionBatch, ExecutionResult
│   ├── engine-backend/         # ComputeBackend trait, CPU SIMD, Metal, Vulkan backends
│   ├── engine-scheduler/       # Continuous batching, chunked prefill, n-gram speculation
│   ├── engine-server/          # Axum OpenAI-compatible SSE server + /metrics
│   └── engine-cli/             # `vortex serve` and `vortex bench` CLI
└── shaders/
    ├── metal/                  # .metal kernels (paged_attention, fused_dequant_gemv, rmsnorm, rope)
    └── vulkan/                 # .comp GLSL kernels compiled to SPIR-V
```

---

## 4. Hard Engineering Invariants

Claude Code must enforce these invariants in every commit:

1. **Zero Hot-Path Allocations:** Pre-allocate decode-loop buffers (`gpu_slot_table`, `ExecutionBatch`, KV slabs) at startup. Do not call `Vec::new()` or `Box::new()` inside the per-token decode loop.
2. **Exact 64-Byte `BlockMeta` Alignment:** `BlockMeta` must remain `#[repr(C, align(64))]` with a compile-time assertion:
   `const _: () = assert!(std::mem::size_of::<BlockMeta>() == 64);`
3. **4 KiB Direct-I/O Alignment:** All NVMe buffers and `nvme_lba` file offsets must be aligned to `4096` bytes for `O_DIRECT` (Linux) and `F_NOCACHE` (macOS).
4. **Pinning Safety:** Any KV block with `ref_count > 0` or `state == BlockState::Prefetching` must never be evicted.
5. **No Silent Fallbacks:** If a GPU shader fails to compile or Direct I/O alignment fails, return an explicit `EngineError`. Never silently degrade to buffered I/O or CPU fallback without logging a `tracing::warn!`.

---

## 5. Core Data Structures & Contracts

### 5.1 Paged KV Cache Metadata (`engine-kv`)
Block size $B$ defaults to `16` tokens (configurable to `32`).

```rust
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8};

#[repr(C, align(64))]
pub struct BlockMeta {
    pub hash: u128,                  // Offset 0  (16B): Chained XXH3-128 hash (0 = unsealed tail)
    pub parent_hash: u128,           // Offset 16 (16B): Preceding block hash
    pub ref_count: AtomicU32,        // Offset 32 (4B):  Active sequences pinning this block
    pub physical_slot: u32,          // Offset 36 (4B):  Slot index in current tier
    pub nvme_lba: u64,               // Offset 40 (8B):  4KiB-aligned offset in kv_cache.bin
    pub last_access_tick: AtomicU64, // Offset 48 (8B):  Monotonic scheduler tick
    pub tier: AtomicU8,              // Offset 56 (1B):  0=VRAM/Unified, 1=PinnedRAM, 2=NVMe
    pub state: AtomicU8,             // Offset 57 (1B):  0=Free, 1=Active, 2=Cached, 3=Prefetch, 4=Evict
    pub tree_depth: u16,             // Offset 58 (2B):  Distance from root (Leaf-First LRU)
    pub flags: AtomicU8,             // Offset 60 (1B):  Bit 0=Dirty, Bit 1=MirroredOnNvme
    pub _pad: [u8; 3],               // Offset 61 (3B):  Explicit padding -> 64B total
}
const _: () = assert!(std::mem::size_of::<BlockMeta>() == 64);
```

- **Chained Prefix Hash:** `H_i = XXH3_128(H_{i-1} || tokens[0..B] || model_id || kv_dtype || lora_id)`
- **Leaf-First LRU Eviction:** Evict `Cached` blocks (`ref_count == 0`) with the highest `tree_depth` first, breaking ties by lowest `last_access_tick`.
- **Default Watermarks (tunable):** Low = 70% (pause eviction), High = 85% (async demote Tier 0 → Tier 1 → Tier 2), Critical = 95% (instant drop of `MirroredOnNvme` blocks, then preempt lowest-priority sequence).

### 5.2 Control-to-Execution Protocol (`engine-proto`)
```rust
pub struct ExecutionBatch {
    pub batch_id: u64,
    pub num_prefill_tokens: u32,
    pub num_decode_seqs: u32,
    pub token_ids: Vec<u32>,
    pub positions: Vec<u32>,
    pub slot_mapping: Vec<u32>,       // Target KV slot per token
    pub block_tables: Vec<u32>,       // Flattened SequenceBlockTable.gpu_slot_table
    pub block_table_offsets: Vec<u32>,
    pub context_lens: Vec<u32>,
}

pub struct ExecutionResult {
    pub batch_id: u64,
    pub sampled_tokens: Vec<(u64, u32)>, // (seq_id, next_token_id)
    pub telemetry_us: u64,
}
```

### 5.3 Compute Backend Trait (`engine-backend`)
```rust
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn alloc_kv_pool(&mut self, num_blocks: usize, block_bytes: usize) -> Result<BufferHandle>;
    fn copy_kv_block_async(&self, src_ram: *const u8, dst_slot: u32, len: usize) -> Result<FenceId>;
    fn poll_fence(&self, fence: FenceId) -> bool;
    fn execute_batch(&mut self, batch: &ExecutionBatch) -> Result<ExecutionResult>;
}
```
*Note for Apple Silicon (Metal):* Use `MTLResourceStorageModeShared` so Tier 0 and Tier 1 share unified physical memory and NVMe reads land directly in GPU-visible buffers without an extra H2D copy.

---

## 6. Build, Lint & Verification Commands

Run these after every meaningful change:
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

---

## 7. Phased Implementation Plan & Verification Gates

Work through one phase at a time. **Do not start the next phase until the current phase's Verification Gate passes.**

### Phase 1: Workspace, Core & Weight Loader (`engine-core`, `engine-weights`)
1. Initialize Cargo workspace and all 8 crate skeletons.
2. Implement `EngineError`, Llama-3 / Qwen-2.5 model config parser, and `tokenizers` wrapper.
3. Implement zero-copy Safetensors loader, GGUF header/tensor reader, and 4 KiB-aligned MoE expert slice index.
- **Gate 1:** `cargo test -p engine-weights` parses a synthetic/tiny model, validates tensor shapes and dtypes, and passes with zero clippy warnings.

### Phase 2: Paged KV Cache & Protocol (`engine-kv`, `engine-proto`)
1. Implement `BlockMeta` slab, free list, chained `XXH3-128` prefix index, CoW tail forking, and Leaf-First LRU eviction.
2. Implement 4 KiB-aligned `kv_cache.bin` raw block allocator and async prefetch worker (`io_uring` on Linux, `F_NOCACHE` worker pool on macOS).
3. Implement lock-free SPSC ring buffer and `ExecutionBatch` / `ExecutionResult` structs.
- **Gate 2:** Stress tests prove 0 leaked blocks, prefix deduplication on shared prompts, and bit-exact KV round-trip through NVMe spill/restore.

### Phase 3: Compute Backends (`engine-backend`)
1. Implement CPU reference backend (FP32/FP16 + ARM NEON / AVX-512) as numerical ground truth.
2. Implement Metal backend kernels (`fused_rmsnorm_residual`, `rope_inplace`, `fused_dequant_gemv`, `paged_attention_v1`).
3. Implement Vulkan (`ash` + SPIR-V) backend with dedicated compute and transfer queues.
- **Gate 3:** Numerical parity tests confirm Metal and Vulkan outputs match the CPU reference within `1e-3` (FP16) across prefill and decode steps.

### Phase 4: Scheduler, Speculation & Server (`engine-scheduler`, `engine-server`, `engine-cli`)
1. Implement continuous batching loop with chunked prefill (`max_prefill_chunk = 512`) and NVMe admission lookahead.
2. Implement n-gram lookahead speculative decoding with clean tail-token rollback.
3. Implement `axum` OpenAI-compatible `/v1/chat/completions` (SSE) + `/metrics` and `vortex serve` / `vortex bench` CLI.
- **Gate 4:** End-to-end integration test serves 8 concurrent streaming requests sharing a 4k-token system prompt, verifying prefix-cache hits and clean shutdown.

---

## 8. Claude Code Operating Rules
- **Plan First:** Before writing code for a phase, outline the files you will create/edit and confirm the exact structs/traits.
- **Test-Driven Verification:** Write unit tests alongside every module. Never mark a phase complete without showing passing `cargo test` and `cargo clippy` output.
- **Keep Diffs Focused:** Work within one crate at a time unless a cross-crate interface change is required.
