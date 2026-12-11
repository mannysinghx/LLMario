# vortex-engine: progress

Where the work stands, so any session or person can pick it up. The specification is
[../CLAUDE.md](../CLAUDE.md); phases and gates are its §7. Side effects outside the working tree
are logged in the repository's [docs/OPS_LOG.md](../../docs/OPS_LOG.md).

`vortex-engine/` is a standalone Cargo workspace inside the LLMario repository (owner, 2026-12-10:
"Standalone workspace"). It is not a member of the root workspace and shares no code with the
existing engine under `crates/engine/`; two files were ported from it by copying (see Phase 1).

## Where it stopped (2026-12-10)

- Branch `claude/vortex-engine-llm-inference-d56b96`, based on `main` 9664ee1. It is pushed to
  origin (owner, 2026-12-10: "Yes, run CI and push") once `scripts/ci-local.sh` and
  `vortex-engine/scripts/ci-local.sh` both pass on the head; `git ls-remote origin
  refs/heads/claude/vortex-engine-llm-inference-d56b96` equal to the local head means that
  happened. No pull request is open, and the branch is not merged into `main`.
- **Phase 1 is done and Gate 1 passes** on macOS and Linux (see below). Commits: 8ec516b (the
  workspace and Phase 1), a2afe2d (removes six unused workspace dependency entries and makes the
  CI script fail on any warning), then this record. The build image is detached.
- Nothing uncommitted. Phase 2 has not been started and needs the owner's go-ahead (see "Open
  decisions").

## Done and verified

### Phase 1: workspace, core and weight loader

| Piece | Where | Proved by |
|---|---|---|
| Workspace, 8 crates, edition 2024 | `Cargo.toml`, `crates/*` | `cargo test --workspace` builds all eight |
| `EngineError`, `Result` | `engine-core/src/error.rs` | 2 unit tests |
| 4 KiB alignment helpers (`DIRECT_IO_ALIGN`, `align_up`, `align_down`, `ensure_direct_io_aligned`) | `engine-core/src/align.rs` | 2 unit tests |
| `EngineConfig`, `Watermarks` (16-token blocks, 70/85/95 %, prefill chunk 512) | `engine-core/src/config.rs` | 4 unit tests |
| `ModelConfig` for Llama-3 and Qwen-2.5, from `config.json` and from GGUF metadata | `engine-core/src/arch.rs` | 10 unit tests; both sources give an equal config for Qwen2.5-7B's values |
| `Tokenizer` and `StreamDecoder` over `tokenizers` 0.23.2 | `engine-core/src/tokenizer.rs` | 6 unit tests on a byte-level BPE built in the test; streaming output equals one-shot decode on multi-byte text |
| `Dtype` and `QuantLayout` (13 plain types, 27 ggml block types) | `engine-weights/src/dtype.rs` | 7 unit tests; every block size recomputed from the C struct fields |
| GGUF v2/v3 reader, zero-copy | `engine-weights/src/gguf.rs` | 3 unit tests, `tests/malformed.rs` (10 GGUF tests), `tests/tiny_model.rs` |
| Safetensors reader, zero-copy | `engine-weights/src/safetensors.rs` | `tests/tiny_model.rs`, `tests/malformed.rs` (2 tests); files written by the `safetensors` crate itself |
| `MoeSliceIndex` with 4 KiB-aligned ranges | `engine-weights/src/moe.rs` | 5 unit tests, `tests/moe_slices.rs` (3 tests): every slice read back by offset from a GGUF and a safetensors file |
| Skeletons: `engine-kv`, `engine-proto`, `engine-backend`, `engine-scheduler`, `engine-server`, `engine-cli` (`vortex` exits 2 with "not implemented yet") | `crates/*` | compile; `cargo run -p engine-cli` exits 2 |

**Gate 1** ("`cargo test -p engine-weights` parses a synthetic/tiny model, validates tensor shapes
and dtypes, and passes with zero clippy warnings").

On the commit, with `VORTEX_CI_CACHE=/Volumes/LLMarioBuild/vortex-ci vortex-engine/scripts/ci-local.sh`
(source from `git archive`, Rust 1.100.1, 2026-12-10 20:05 PST):

- 8ec516b: macOS arm64 PASS and Linux arm64 (Docker) PASS, 56 tests passed and 0 failed on each,
  fmt and clippy clean. The logs showed six cargo warnings, "unused workspace dependency", for
  the engine crates listed in `[workspace.dependencies]` that nothing depends on yet. Rust 1.92.0
  on the working tree had not printed them, and `-D warnings` does not turn cargo's own warnings
  into errors, so the run still passed.
- a2afe2d (20:07 PST): macOS arm64 PASS and Linux arm64 PASS, 56 tests passed and 0 failed on
  each, 0 warning lines. This is the run that proves Gate 1.
- The tightened script was then pointed at 8ec516b (`--only macos`) and failed it with 14 warning
  lines, so the warning check works. The pass record the older script had written for 8ec516b was
  deleted, because the current runner does not pass that commit.
- The commit that carries this record changes documents only. `scripts/ci-local.sh` is run on it
  after it is made; `<git common dir>/ci-local/vortex-<sha>.pass` for the head of the branch means
  that run passed.

On the working tree before the first commit, macOS arm64, Rust 1.92.0:

- `cargo fmt --all -- --check`: clean.
- `cargo clippy --workspace --all-targets -- -D warnings`: no warnings.
- `cargo test --workspace --no-fail-fast`: 56 passed, 0 failed (engine-core 24; engine-weights 15
  unit + 12 `malformed` + 3 `moe_slices` + 2 `tiny_model`).
- `tests/tiny_model.rs` is the gate itself: a two-layer Llama-3 as GGUF (F32, F16, Q8_0, Q4_0,
  Q4_K; 21 tensors) and a two-layer Qwen-2.5 as safetensors (F32, F16, BF16, I64; 29 tensors).
  Each tensor's shape, dtype, byte size and bytes are checked, the view is shown to point into the
  mapping, and the shapes are checked against the parsed `ModelConfig`.
- The tests were checked against seven deliberate breaks of the code (GGUF dimensions not
  reversed, a wrong Q4_K block size, a wrong stacked-expert stride, an unaligned `aligned_offset`,
  a wrong safetensors data offset, the GGUF alignment check removed, the GGUF end-of-file check
  removed). Each made at least one test fail; the sources were restored afterwards.
- Licences: all 99 third-party packages in `Cargo.lock` are inside the allow-list of the
  repository's `deny.toml` (read from `cargo metadata`; cargo-deny itself was not run on this
  workspace).

**Ported by copying** from the existing engine, same licence (Apache-2.0): the ggml type ids and
block sizes (`crates/engine/core/src/dtype.rs`) and the GGUF header parser
(`crates/engine/formats/src/gguf.rs`). Differences are listed at the top of each new file.

## In flight / interrupted

Nothing.

## Open decisions (owner decides; each must be settled before the phase named)

The specification and this repository's own measured record disagree on these. Nothing in Phase 1
depends on them.

1. **Phase 2: Direct I/O on macOS.** `CLAUDE.md` wants `F_NOCACHE` for the NVMe tier.
   `docs/engine/ROADMAP.md` (verdicts table) records "Direct I/O, `F_NOCACHE`, DirectStorage:
   discrete GPUs only; on unified memory it defeats the zero-copy mapping Metal uses".
2. **Phase 2: block hash.** `CLAUDE.md` wants unsalted XXH3-128. The existing engine uses a
   SHA-256 chain with a per-client salt slot (`crates/engine/kv/src/lib.rs`), chosen with a
   prefix-cache side channel in mind. XXH3 is not collision-resistant against a chosen input.
3. **Phase 2-3: block size.** `CLAUDE.md` defaults to 16 tokens; the existing engine uses 32 and
   requires the block to be at least the attention kernel's tile.
4. **Phase 3: hardware for Gate 3.** No Vulkan GPU and no x86 machine is available. Software
   Vulkan in a Linux container should be able to prove numerical parity but not speed (not tried).
   Whether AVX-512 code can be run at all on this Mac is unchecked.
5. **Phase 4: n-gram speculation.** `ROADMAP.md` records +225 % on quoting and -10 % elsewhere, so
   "only behind an acceptance gate"; `CLAUDE.md` has no gate.
6. **Now: repository CI.** `scripts/ci-local.sh` (the repository's runner) does not run this
   workspace, and its cargo-deny job does not read `vortex-engine/Cargo.lock`. Until the owner
   wants them joined, `vortex-engine/scripts/ci-local.sh` must be run on every commit that touches
   `vortex-engine/` before it is pushed.

## Known limits of Phase 1 (by design, each an explicit error, none silent)

- GGUF split sets (`split.count` > 1) are refused: `engine-weights/src/gguf.rs`, `GgufFile::open`.
- `MoeSliceIndex` is dense: a model that mixes dense and MoE layers is refused
  (`engine-weights/src/moe.rs`, `MoeSliceIndex::build`). Stacked expert tensors in safetensors
  files are not recognised (only the per-expert naming is).
- Safetensors dtypes F4, F6, F8 and C64 are refused by name.
- `ModelConfig` accepts `model_type` / `general.architecture` `llama` and `qwen2` only.
- `tokenizers` is built without its default features (no Oniguruma, no esaxx C++ code), with the
  pure-Rust `fancy-regex` engine. Its speed against the default build has not been measured.
- Neither CI leg compiles x86_64 code (both run on arm64). Phase 1 has no architecture-specific
  code.

## Next steps, in order

1. Owner: decide items 1-3 and 6 above, and whether and when this branch goes to `main`.
2. Phase 2 (`engine-kv`, `engine-proto`), per `CLAUDE.md` §8 "Plan First": outline the files and
   confirm the structs before writing code. Starting points: `BlockMeta` exactly as in §5.1 with
   the compile-time size assertion; `ExecutionBatch` / `ExecutionResult` as in §5.2;
   `engine_core::ensure_direct_io_aligned` for every `nvme_lba`.
3. Gate 2: stress tests for 0 leaked blocks, prefix deduplication, bit-exact NVMe round trip.

## How to resume

```bash
# Build output goes to the external build image; attach it first (see docs/OPS_LOG.md).
diskutil image attach --nobrowse "/Volumes/ARGUS5/AIPROJECTS/LLMarioBuild.sparsebundle"
cd vortex-engine    # `target` is a link into the image; it is not in git, recreate it in a new checkout
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
# Before any push: the same on the exact commit, macOS and Linux.
VORTEX_CI_CACHE=/Volumes/LLMarioBuild/vortex-ci scripts/ci-local.sh
```

Inputs: none outside the repository. Every model and tokenizer file the tests use is generated by
the tests in a temporary directory.
