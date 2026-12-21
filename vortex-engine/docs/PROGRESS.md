# vortex-engine: progress

Where the work stands, so any session or person can pick it up. The specification is
[../CLAUDE.md](../CLAUDE.md); phases and gates are its §7. Side effects outside the working tree
are logged in the repository's [docs/OPS_LOG.md](../../docs/OPS_LOG.md).

`vortex-engine/` is a standalone Cargo workspace inside the LLMario repository (owner, 2026-12-10:
"Standalone workspace"). It is not a member of the root workspace and shares no code with the
existing engine under `crates/engine/`; two files were ported from it by copying (see Phase 1).

## Start here (current as of 2026-12-15 16:15 PST)

This section is the snapshot to resume from. Everything below it is history, newest first. The
older sections near the end ("In flight", "Open findings", "Next steps", "How to resume") were
written by 2026-12-12; where they disagree with this section, this section is right.

### 1. Where it stopped

- **2026-12-15 16:15 PST: work handed over to another tool (owner: "after this stop the
  progress and log it in progress document. we will pick this up from openai codex"; then
  "skip CI, just push it now").** The row-advice implementation (section 4, item 1) is
  committed and pushed on `claude/vortex-stage8`, **without local CI** on the owner's word.
  Run both local CI scripts on it before anything else is built on top of it.
  - **Built:** everything in `docs/STAGE8_ROW_ADVICE_DESIGN.md` §§3-8 (list in the log entry
    of 16:15 below).
  - **Checked before the push:** `cargo fmt --check` clean; `cargo +1.100.1 clippy
    --workspace --all-targets -D warnings` clean; `cargo test --workspace` 465 passed /
    0 failed / 47 ignored; release `zero_alloc` (engine-backend with Vulkan, engine-scheduler
    both tests) all pass; the cold-page test decided (not "inconclusive") 5 of 5 runs;
    Qwen2.5-0.5B on Metal with hints on, off and `alt`: 33 steps identical.
  - **Not checked:** local CI (both scripts); mutations M369-M377 (the run was stopped at
    M369 for the push; M362-M368 were all caught); a review pass; the real-Qwen4 timing
    (design §9, which needs the owner's word and Docker stopped).
  - The mutation run was stopped while M369 had `advice.rs` mutated; that one line was put
    back by hand and every other mutated pattern was confirmed original before committing.
  - On this Mac the branch is checked out in the worktree
    `/Volumes/ARGUS5/PROJECTS/LLMario/.claude/worktrees/kind-easley-68624b`. The main checkout
    `/Volumes/ARGUS5/PROJECTS/LLMario` stays on `main`.
  - To confirm on resuming: `git fetch origin && git log -1 origin/claude/vortex-stage8`
    (expect the commit "row advice: hint each batch's table rows", or the latest push in
    `docs/OPS_LOG.md`), and `pgrep -fl 'real_logits|vortex|swap-guard|mutation-check'`
    (expect nothing).
- **It is the tip of one straight line of branches.** Every other `claude/vortex-*` branch,
  local or on GitHub, is an ancestor of it:
  - `vortex-engine-llm-inference-d56b96` (Phases 1-4 and the speed work);
  - `vortex-model-support` (stages 1-2);
  - `vortex-stage3-blocks`, `vortex-stage3-part-b`;
  - `vortex-stage4-qwen4`, `vortex-stage5-serve`, `vortex-stage6-sparse`, `vortex-stage7-gpu`;
  - `vortex-stage8`.
  - Each older local branch also has 1 to 4 record-only commits that its GitHub copy lacks;
    `claude/vortex-stage8` carries all of them.
- **Nothing is in `main`.** `origin/main` (9664ee1) is an ancestor; stage 8 is 132 commits
  ahead (with the push record) and 0 behind. Whether to open a pull request
  into `main` is the owner's call; none is open.
  - `main` has no `vortex-engine/`, and its `docs/PROGRESS.md` still names the oldest vortex
    branch. Start from `claude/vortex-stage8`, not from `main`.
- **Nothing is running.** No server, test or background job of this work is left. Docker
  Desktop and its `forma-workflows-n8n-1` container were started again after the last real run
  (docs/OPS_LOG.md, 14:47).
- **In flight:** the row-advice implementation's remaining checks (section 1, "Not checked").
  Nothing is half-written in the code.

### 2. What is built

`vortex-engine/` is a standalone Rust 2024 workspace inside the LLMario repository, with its own
`Cargo.lock`. It is not a member of the root workspace. Its specification is
[../CLAUDE.md](../CLAUDE.md).

| Crate | What it does |
|---|---|
| `engine-core` | `EngineError`; configs; the five model recipes (`ModelArch`: llama, qwen2, qwen3, qwen3moe, qwen4exp); `Qwen4Config`; the tokenizer (HF `tokenizers`, built from `tokenizer.json` or from the GGUF vocabulary). |
| `engine-weights` | Zero-copy mmap readers for safetensors and GGUF, including split GGUF sets; quantised block layouts; the MoE expert-slice index. |
| `engine-kv` | The paged KV cache: 64-byte `BlockMeta`; chained XXH3-128 prefix sharing; copy-on-write forks; three tiers (memory, pinned host, `kv_cache.bin` on NVMe with direct I/O); leaf-first LRU with watermarks; io_uring and thread-pool I/O. |
| `engine-proto` | Two lock-free SPSC rings between the control and execution threads; recycled `ExecutionBatch` / `ExecutionResult`. |
| `engine-backend` | The `ComputeBackend` trait; the model description (`ModelWeights`, `Layer`, `Mixer`, ...); three backends (below). |
| `engine-scheduler` | Continuous batching, chunked prefill (512), admission with NVMe lookahead, preemption, n-gram speculation, the sampler; `launch()` from a model file to a running engine. |
| `engine-server` | OpenAI-compatible HTTP on axum: `POST /v1/chat/completions` (JSON or SSE), `GET /v1/models`, `GET /health`, `GET /metrics`. HTTP/1.1 and cleartext HTTP/2, no TLS. |
| `engine-cli` | The `vortex` binary: `serve`, `bench`, `inspect`, `help`. |

**Backends and models:**

| Family | CPU | Metal | Vulkan |
|---|---|---|---|
| llama, qwen2 (dense) | yes | yes | yes |
| qwen3 | yes | yes | refused (query and key head norms, among others) |
| qwen3moe | yes | yes | refused (head norms, experts) |
| qwen4exp (Qwen4-35B-A3B) | yes | yes | refused (hyper-connections and the rest) |

- **The CPU backend** is the numerical reference: NEON, several threads, the same bits for any
  thread count.
- **Metal** uses unified memory: the model's mapping is the weights buffer. It gives the same
  bits whatever the batch, and has a profile mode.
- **Vulkan** (1.3; MoltenVK on a Mac, Mesa in Linux CI) runs the dense llama and qwen2 models
  only, and only from a single file: it refuses matrices in a later file of a split GGUF set
  (`model.rs` `gpu_refusal`). Stage 7 part F would bring it the new blocks; not started.
- **Weight formats:** F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K and Q6_K everywhere; Q5_K on the CPU
  and Metal; IQ4_NL matrices on the CPU only. Embedding tables in any of these work on every
  backend.
- Qwen3, Qwen3-MoE and Qwen4 are read from GGUF only. The MTP layer of Qwen4 is not run.

**The real Qwen4-35B-A3B** (Unsloth UD-Q4_K_XL, 36.2 GB in two files), against llama.cpp b13132:
- **Correctness:**
  - Greedy tokens match llama.cpp on the short chats, and on the long prompts up to a late
    split: 2,000 tokens 32 of 32; 2,100 tokens 23 of 32; 7,957 tokens 23 of 38.
  - The splits are a near-tie (2,100) and arithmetic drift between the two engines (7,957),
    settled in MODEL_SUPPORT_PLAN.md, stage 6 part E.
  - Metal gives the CPU's tokens, except one near-tie at step 30 of the 2,000-token prompt
    (stage 7 part E).
  - The 7,957-token prompt finds its hidden fact.
- **Speed on Metal, 2,000-token prompt then 32 steps (stage 8):**
  - decode about 50 tokens a second (0.635 s for 32 steps; 17.6 ms of GPU a step), against
    llama.cpp's 73.6;
  - prefill: 2,000 tokens in about 8.8 s of wall time with the model's pages warm (8.5 s of it
    GPU), about 230 tokens a second; about 20.5 s (97 a second) when the pages are cold.
    llama.cpp: 1,211 a second. Prefill is the big gap.
  - Measured 2026-12-15 on the engine code of c44f2bf (the MoE overlap on), Apple M4 Max with
    64 GB, Docker stopped, the prompt in chunks of 512; medians of 6 runs
    (STAGE8_STEP_MEASUREMENTS.md, "The MoE overlap on the real Qwen4").
- **Memory:** wired memory rises about 23,200 MiB (22.7 GiB; llama.cpp 23,433 MiB); peak
  footprint about 0.5-0.9 GB across the recorded runs (MODEL_SUPPORT_PLAN.md, stage 8 D1). The
  16 GB goal is not met; stage 8 part D2 is aimed at it.

**Tests:** the last local CI pass, on c44f2bf, was macOS 488 passed / 0 failed / 48 ignored and
Linux 424 / 0 / 50. `cargo test --workspace` after row advice: 465 / 0 / 47 (local, not CI).
`scripts/mutation-check.py` has 377 mutations; M369-M377 (row advice) have not been run.

### 3. Stages and status

The plan is `docs/MODEL_SUPPORT_PLAN.md`. Its opening paragraphs and its "Have it?" table
predate stage 1; the stage sections further down are current.

| Stage | What | Status |
|---|---|---|
| Phases 1-4 | the engine in CLAUDE.md §7: weights, KV cache, backends, scheduler, server, CLI | done and pushed. Gate 3 passed with recorded exceptions; Gate 4 passed, its Vulkan leg on MoltenVK only. |
| Speed steps 1-6 | Metal, Vulkan and CPU-thread speed against llama.cpp | done and pushed |
| 1 | split GGUF sets, Q5_K and IQ4_NL, the Qwen4 config, `vortex inspect` | done and pushed |
| 2 | the forward pass as a list of blocks, bits unchanged | done and pushed |
| 3 A, B | new CPU blocks (q/k norms, MoE, IMRoPE, gated attention, delta nets, hyper-connections, n-gram embeddings); llama.cpp parity harness | done and pushed |
| 4 | the qwen4exp recipe on the CPU; recurrent state slots | done and pushed |
| 5 | serving Qwen4: GGUF tokenizer, chat template, recurrent state in the scheduler; the real file on the CPU | done and pushed |
| 6 | sparse attention past 2,048 tokens | done and pushed |
| 7 A-E | the new blocks on Metal; the real file on Metal | done and pushed. **Part F (Vulkan) and IQ4_NL matrices on Metal: not started.** |
| 8 | memory and speed | in progress, below |
| 9, 10 | more families; features (structured output, tools, LoRA, ...) | plan only |

**Stage 8, part by part:**
- **A**, measure first: done.
- **D1**, bind only the ranges kernels read: done.
- **C**, decode: partly done.
  - Done: a faster `moe_route`; a faster `moe_shared_gate`; matrix kernels that reserve only
    the threadgroup memory they use; the MoE block's independent calls on a concurrent encoder
    (0a005ee; design in `STAGE8_MOE_OVERLAP_DESIGN.md`).
  - Not done: fused kernels; the delta rule.
- **B** (prefill), **D2** (expert cache toward 16 GB), **E** (prefix reuse for recurrent
  models), **F** (MTP speculation), **G** (benchmarks): not started.

Where the time goes now is in `docs/STAGE8_STEP_MEASUREMENTS.md`:
- **GPU, 17.6 ms a step** since the MoE overlap (18.3 ms before it). The breakdown, measured
  before the overlap: Q8_0 products 5-7 ms, expert products 3-5 ms, the output head 1.5 ms.
- **Host, 1.1 ms a step:** encoding 0.53, the wait 0.29, argmax 0.27.
- **On new text, a further 2.5 ms a step:** cold n-gram table rows read one at a time.

### 4. Waiting for the owner (nothing here is approved yet)

Newest first.
1. **Finish the row-advice work** (implemented and pushed 2026-12-15 16:15, unverified by CI):
   - run both local CI scripts on the pushed head (section 6);
   - run the remaining mutations alone: `python3 -I scripts/mutation-check.py $(seq 369 377)`
     (each must say CAUGHT; then `git status --short` clean, `rm -rf scripts/__pycache__`);
   - a review pass over the diff of that commit;
   - mark `docs/STAGE8_ROW_ADVICE_DESIGN.md` "as implemented" with anything that differs;
   - the real-Qwen4 timing (design §9), only with the owner's word: `VORTEX_REAL_ADVICE=alt`
     in `tests/real_logits.rs` hints every other batch and prints each batch's wall time;
     new prose is needed each run, since cached rows hide the effect.
2. **Push** any later local commits (now only the push record). Both local CI scripts must
   pass on the new head first.
3. **Other unapproved levers:**
   - the step-time candidates in MODEL_SUPPORT_PLAN.md "Where a step's time goes": the
     `moe_shared_gate` chunked order (changes bits), the `delta_rule` state layout, the output
     head, the Q8_0 shapes;
   - the host levers in STAGE8_STEP_MEASUREMENTS.md: indirect command buffers, a faster wait,
     argmax on the GPU, starting the row reads as soon as the argmax returns, keeping the
     token embedding resident;
   - the dense-model speed items from before stage 8: "What is left on the CPU" (not started)
     and "What is left on Metal" where stage 8 did not cover it (both in the log below).
4. **Stage 8 part B** (prefill), then D2 and G, then E and F (the outline's order). The
   owner has so far approved A, D1 and single part C items only. Outline decisions 1-4 have
   no recorded answer:
   - 1: memory (D) before speed (B, C), or the proposed order (also MODEL_SUPPORT_PLAN.md's
     open decision 6);
   - 2: may a chunked delta rule change a prefilled token's last bits?
   - 3: speed targets;
   - 4: the snapshot rule for prefix reuse.
5. **Stage 7 part F** (Vulkan) and IQ4_NL matrices on Metal.
6. **A pull request of `claude/vortex-stage8` into `main`.**
7. **Pre-existing Metal hazard, medium severity:** an error between `gpu.pass()` and `finish()`
   drops an encoder that was never ended, and Metal stops the process. The design documents
   call it R10 / risk 8.
8. **Older and still open:**
   - findings 1, 2, 3, 4, 5, 7, 8, 9, 10, 13, 14, 16, 17, 18, 20, 21 (a driver limit), 23, 24
     and 25. 6 is settled, 12 and 15 are for the record only, 11, 19 and 22 are overtaken by
     later work, 26 and 27 are fixed. Findings 1-16, 22 and 23 are under "Open findings"
     below; 17-21 and 24-27 come after it, under "Known limits of Phase 1";
   - the dropped `</think>` in served replies (stage 10);
   - MODEL_SUPPORT_PLAN.md's open decisions 3, 5, 6, 7 and 8 (1 and 2 are settled; 4 is the
     standing rule to ask before each real-model run).

### 5. Rules this work follows

- **Approval:**
  - Nothing is pushed, merged, run on the 36 GB model, or started on the next piece without the
    owner's word for that action.
  - Changes are proposed, approved, built, checked, committed locally, then pushed as one batch.
  - Ask before stopping or restarting any service, Docker included.
- **Activity log:** every action with a side effect outside the working tree gets one line in
  the repository's [docs/OPS_LOG.md](../../docs/OPS_LOG.md): time · what · why · how to undo ·
  verified. This covers pushes, Docker stops and starts, and real runs.
- **Before every commit:**
  - `cargo fmt --all -- --check`;
  - `cargo +1.100.1 clippy --workspace --all-targets -- -D warnings` (CI uses 1.100.1, and this
    Mac's default 1.92 misses lints);
  - `cargo test --workspace`;
  - the mutation entries for changed code.
- **Before every push**, on the exact commit (a clean checkout, never the working tree):
  - both local CI scripts (section 6);
  - if `vortex-engine/Cargo.lock` changed, `cargo deny` by hand (section 6): neither script
    audits this lockfile (finding 3);
  - CI never runs on GitHub. Don't push for CI, and don't read GitHub checks.
- **The repository is public:**
  - commit as `mannysinghx <mannysinghx@users.noreply.github.com>`;
  - before committing, scan the staged diff. This must print nothing:
    `git diff --cached | grep -nE '/Users/|/home/|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY' | grep -v users.noreply.github.com`.
    Also look for the owner's own names and accounts.
- **Engine invariants (CLAUDE.md §4):**
  - no allocation in the decode loop (`tests/zero_alloc.rs` counts it);
  - no silent fallback: an explicit `EngineError`, or a `tracing::warn!`;
  - open-source dependencies only: no CUDA, no closed runtimes, no Accelerate, no paid APIs.
- **Large files** (models, downloads) live under `/Volumes/ARGUS5/AIPROJECTS`, never on the
  internal disk. Downloading needs the owner's word.
- **Real Qwen4 runs:**
  - Stop Docker first (Metal needs about 36-40 GB free). Then check `sysctl vm.swapusage`,
    `memory_pressure | tail -1` and, for a timing run, that the Mac is otherwise idle
    (`top -l 1 | head`).
  - Run under `scripts/swap-guard.sh`, which stops the run if swap grows by 2 GB.
  - Afterwards: `docker desktop start`, then `docker start forma-workflows-n8n-1`.
  - Log each step in OPS_LOG.
- **`scripts/mutation-check.py`:**
  - run it alone: no builds or edits meanwhile;
  - afterwards `git status --short` must show nothing new; also remove any
    `scripts/__pycache__` that a syntax check left.
- **Temporary timing code** is restored from a saved copy afterwards and never committed.

### 6. How to resume

**On this Mac:**
```bash
cd /Volumes/ARGUS5/PROJECTS/LLMario/.claude/worktrees/kind-easley-68624b   # the branch is checked out here
git status        # expect: On branch claude/vortex-stage8
# The main checkout (/Volumes/ARGUS5/PROJECTS/LLMario) stays on main; git refuses a branch that
# another worktree holds. For a new worktree, use a new branch name:
#   git worktree add <path> -b <new-name> claude/vortex-stage8
# Build output lives on an APFS image on the external drive; attach it if it isn't mounted:
diskutil image attach --nobrowse /Volumes/ARGUS5/AIPROJECTS/LLMarioBuild.sparsebundle
cd vortex-engine
# `target` is a link into /Volumes/LLMarioBuild (not in git). In a new checkout or worktree:
#   mkdir -p /Volumes/LLMarioBuild/<name>/vortex-engine-target
#   ln -s /Volumes/LLMarioBuild/<name>/vortex-engine-target target
cargo fmt --all -- --check
cargo +1.100.1 clippy --workspace --all-targets -- -D warnings
cargo test --workspace
export VORTEX_VULKAN_LOADER=/opt/homebrew/lib/libvulkan.dylib   # brew install molten-vk vulkan-loader
cargo test --release -p engine-backend --test zero_alloc -- --include-ignored   # Metal, plus the ignored Vulkan loop
cargo test --release -p engine-scheduler --test zero_alloc
# Dependency audit, by hand, when Cargo.lock changed (advisories fail on finding 2):
cargo deny --manifest-path Cargo.toml --config ../deny.toml check licenses bans sources
```

**Local CI before a push** (Docker running; from the repository root; `<sha>` is the commit to
push):
```bash
VORTEX_CI_CACHE=/Volumes/LLMarioBuild/vortex-ci vortex-engine/scripts/ci-local.sh <sha>
LLMARIO_CI_NO_PULL=1 scripts/ci-local.sh <sha>
```
- The first script runs the engine on macOS and on Linux (arm64 Docker, Mesa Vulkan).
- The second runs the rest of the repository. Keep `LLMARIO_CI_NO_PULL=1`, or it may pull a
  newer `rust:1-bookworm`, which the first script would then use as its Rust version.
- Results go to `$(git rev-parse --git-common-dir)/ci-local/` (on this Mac
  `/Volumes/ARGUS5/PROJECTS/LLMario/.git/ci-local/`, also from a worktree). A full pass writes
  `vortex-<sha>.pass` (engine) and `<sha>.pass` (repository). The commit passed only if both
  files exist; a missing one means a failure or a partial run.

**Push** (only with the owner's word, after both `.pass` files exist for the head):
```bash
git push origin claude/vortex-stage8            # a fast-forward; never --force
git ls-remote origin refs/heads/claude/vortex-stage8   # must show the pushed sha
```
Then add an OPS_LOG line (time · pushed old..new · the owner's words · undo:
`git push --force-with-lease origin <old>:refs/heads/claude/vortex-stage8` · verified), and
commit it locally; that record goes out with the next push.

**The real model:** `docs/real-qwen4/README.md` has the inputs, the reference outputs,
`run-real.sh`, and how to tell that a run passed. Every stage 8 change was held to "the 33
step lines identical to `steps-dense-2000-metal.txt`". `docs/stage8-host/` holds the text of
the 2026-12-15 cold-row measurement; it has been run since, so it is no longer cold.
Qwen2.5-0.5B
(`/Volumes/ARGUS5/AIPROJECTS/vortex-models/qwen2.5-0.5b-instruct-q4_k_m.gguf`, with its
`qwen2.5-0.5b-instruct-tokenizer/`) is the small model for quick checks; it needs no permission.

**llama.cpp for comparisons:** `/Volumes/ARGUS5/AIPROJECTS/llama.cpp-b13132/build/bin/`
(`llama-server`, `llama-tokenize`). Homebrew's build does not know Qwen4's pre-tokenizer.
Always run llama.cpp with `--no-repack`; repacking filled swap.

**On another machine or platform:**
- **Get the code:** clone the repository and check out `claude/vortex-stage8`. GitHub has
  c44f2bf; the local commits above exist only on this Mac until pushed. They add documents only,
  so the code is the same.
- **Needs:** Rust 1.100.1 with clippy and rustfmt; Docker for the Linux CI leg.
  - macOS: Metal works as is; Vulkan through MoltenVK.
  - Linux: the CPU and Vulkan backends. The packages are those of
    `vortex-engine/scripts/ci-local.sh`'s Vulkan image: mesa-vulkan-drivers, libvulkan1,
    vulkan-tools, glslang-tools, spirv-tools. Qwen4 runs only on the CPU there (Vulkan refuses
    it).
  - `docs/real-qwen4/run-real.sh`, `scripts/swap-guard.sh`, `scripts/memory-sample.py` and
    `docs/stage8-host/fault_bench.rs` are macOS-only. On Linux run
    `cargo test --release -p engine-backend --test real_logits -- --ignored --nocapture` with
    the variables set by hand.
  - On x86-64 nothing is CI-tested, and the CPU backend uses scalar code (finding 13).
- **The models are not in git.** Qwen4-35B-A3B UD-Q4_K_XL comes from Unsloth's GGUF repository
  on Hugging Face (two files: 24,719,106,144 and 11,520,258,240 bytes). Qwen2.5-0.5B-Instruct
  Q4_K_M comes from `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (SHA-256
  `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`).
- The paths above are this Mac's. Override them with `VORTEX_QWEN4_MODEL` (the first file of
  the Qwen4 set; `real_logits` also accepts Qwen2.5 through it), `VORTEX_TEST_MODEL` and
  `VORTEX_TEST_TOKENIZER` (small-model tests), `VORTEX_LLAMA_TOKENIZE` and
  `VORTEX_LLAMACPP_LOGITS` (llama.cpp tools), and `VORTEX_VULKAN_LOADER`. Each test's header
  says what it reads.
- The unit and integration tests need no model: they generate tiny ones.

### 7. Map of the documents

| Document | What it holds |
|---|---|
| this file | the snapshot above, then the dated log of every piece of work and how it was checked |
| [../CLAUDE.md](../CLAUDE.md) | the specification: pillars, crates, invariants, phases and gates |
| [MODEL_SUPPORT_PLAN.md](MODEL_SUPPORT_PLAN.md) | stages 1-10: plan, decisions, and the measured results of each stage |
| [STAGE8_STEP_MEASUREMENTS.md](STAGE8_STEP_MEASUREMENTS.md) | where a decode step's time goes (GPU, host, cold rows), with how to measure again |
| [STAGE8_MOE_OVERLAP_DESIGN.md](STAGE8_MOE_OVERLAP_DESIGN.md) | the MoE overlap: design, as built (§14), measured (§15) |
| [STAGE8_ROW_ADVICE_DESIGN.md](STAGE8_ROW_ADVICE_DESIGN.md) | the row-advice design, waiting for approval |
| [real-qwen4/](real-qwen4/README.md) | real-model inputs, reference outputs, the run script |
| [stage8-host/](stage8-host/) | stage 8's fresh-text inputs, `fault_bench.rs`, `gguftensors.py` |
| [../../docs/OPS_LOG.md](../../docs/OPS_LOG.md) | every side effect outside the working tree, with how to undo it |

**Keeping this section current:** at every stopping point, update sections 1 and 4 (and the
others if they changed), add a dated entry to the log below, and commit.

## Log, newest first

Each entry is one stopping point, as it was written then.

- **2026-12-15 16:15, row advice implemented, committed and pushed without local CI (owner:
  "Yes, implement the row-advice design"; then "skip CI, just push it now"); work moves to
  another tool.** What was built (design `STAGE8_ROW_ADVICE_DESIGN.md`):
  - `engine-weights`: `will_need(map, offset, len)` in `lib.rs` (its own whole-range check,
    since memmap2's `advise_range` checks offset and length separately; `MADV_WILLNEED` on
    unix, `Unsupported` elsewhere); `GgufFile::will_need(part, ..)` and
    `SafetensorsFile::will_need(..)`.
  - `engine-backend/src/model.rs`: `Matrix::row_span` (shared by `row_bytes` and hints),
    `Source::will_need`, `ModelWeights::will_need_row`.
  - `engine-backend/src/advice.rs` (new): `Advisor` and the public `RowAdviceStats`. Rows past
    the matrix are counted as skipped; the first refusal warns once; 64 refusals in a row warn
    again and turn hinting off; `set(true)` clears that.
  - Call sites: Metal `run_batch` after `hash_ple` (embedding rows, then n-gram rows); CPU
    `execute_batch_into` after `hash_ple`, which now returns the hashed rows
    (`cpu/qwen4.rs`). No reordering of uploads.
  - `#[doc(hidden)] set_row_advice(on)` and `row_advice()` on `CpuBackend` and
    `MetalBackend`; `VORTEX_REAL_ADVICE=1|0|alt` in `tests/real_logits.rs`.
  - Tests: three in `engine-weights/src/lib.rs` (including a cold page brought in by the
    hint, via `mincore`; libc is a unix dev-dependency), one in `tests/split_set.rs`, two in
    `model.rs`, four in `advice.rs`, `row_advice_covers_the_rows_read_and_changes_no_bit` in
    `tests/qwen4.rs` (CPU 1 and 4 threads, Metal; exact row counts; same bits off), and
    hint assertions in `tests/split.rs`.
  - Mutations M362-M377 added; M362-M368 run and all CAUGHT; M369-M377 not run.
  - Checks and what is still unchecked: section 1 above.

- **2026-12-15 15:34, pushed `claude/vortex-stage8` c44f2bf..1c052e3 (owner: "Yes, CI then
  push").** Local CI passed on 1c052e3: engine macOS 488 passed / 0 failed / 48 ignored, Linux
  424 / 0 / 50; repository all jobs pass. Five commits, all documents and measurement inputs:
  the host-time and cold-row records, the row-advice design, the "Start here" section and
  `docs/real-qwen4/`. Logged in OPS_LOG.

- **2026-12-15, design: hint each batch's table rows to the OS before reading them (owner:
  "Yes, design it"); design only, recorded locally.**
  - **Benchmark** (`docs/stage8-host/fault_bench.rs`, the real table, fresh random rows):
    - one after another, 16 rows take 1.8-2.1 ms;
    - with `madvise(MADV_WILLNEED)` on all of them first, 0.37-0.39 ms;
    - at 1,024 rows, 115 ms against 11.1 ms;
    - threads do no better.
  - **Design:** `docs/STAGE8_ROW_ADVICE_DESIGN.md`.
    - Hint the n-gram and embedding rows right after they are hashed (Metal `run_batch`, CPU
      `execute_batch_into`), through memmap2's `advise_range`, with one shared `row_span`.
    - No reordering, because profile mode runs the kernels during encoding.
    - Warn once; turn off after 64 refusals in a row.
    - A hidden `set_row_advice` switch and `row_advice` counters.
    - Expected: new-text decode 2.5 ms to about 0.45 ms of row reads a step; a 201-token
      prefill 467 ms to about 40 ms (estimates).
  - **Next is the owner's choice:** implement it.

- **2026-12-15, new text pays for cold n-gram rows at every step (owner: "Yes, run it");
  measured with temporary timers, since removed; no code changed; recorded locally.**
  - On new text the n-gram rows cost a median of 2.5 ms a step, in 267 of 269 steps. Decode
    is 12% slower than the same text warm, and a 201-token prefill spends 467 ms on them.
  - The cause: 16 rows a token from the 10.7 GiB IQ4_NL `per_layer_token_embd` table, each a
    page fault on the external SSD, read one after another.
  - Inputs: `docs/stage8-host/` (the text, its ids, `gguftensors.py`). Numbers and levers:
    `docs/STAGE8_STEP_MEASUREMENTS.md`, last section.
  - **Next is the owner's choice:** design reading the 16 rows at once (lever 1).
  - Docker stopped and started again (OPS_LOG).

- **2026-12-15, where the host's time in a decode step goes (owner: "Profile the host's 2
  ms"; real run: "Yes, run it"). Measured with temporary timers, since removed; no code
  changed. Recorded locally, not pushed.**
  - A warm step is 19.26 ms:
    - GPU 17.37 ms;
    - the engine's host work 1.08 ms: encoding 0.53, the wait's latency 0.29, the argmax
      0.27;
    - the harness's `top_two` 0.75 ms (test only).
  - The cold first run's host uploads cost 1.7 ms a step: page faults on the embedding and
    n-gram rows. UNVERIFIED for a server with new text; the two tables not yet told apart.
  - The numbers, the method and the levers are in `docs/STAGE8_STEP_MEASUREMENTS.md`, last
    section. Next is the owner's choice: none of the levers is approved.
  - Docker stopped and started again (OPS_LOG).

- **2026-12-15, the MoE overlap measured on the real Qwen4 (owner: "Yes, run it");
  pushed: `claude/vortex-stage8` is at c44f2bf (owner: "Yes, run and push"), after local
  CI passed on c44f2bf (engine macOS 488 / 0 failed, Linux 424 / 0; repository: every job
  passed). Not merged into main.**
  - Twelve runs, overlap on and off alternating (`VORTEX_REAL_CONCURRENCY=0`, added to
    `tests/real_logits.rs`); Docker stopped and started again (OPS_LOG).
  - Bits: all 33 steps identical to the stage 8 recording in every run.
  - Decode GPU 18.58 → 17.61 ms a step (median saving 1.06 ms, all 6 pairs positive);
    32-step wall time 0.645 → 0.635 s; prefill unchanged.
  - Numbers: `docs/STAGE8_STEP_MEASUREMENTS.md`, last section.
  - The host's ~2 ms a step is now the larger share of what a step costs beyond the GPU.

- **2026-12-15, implemented: the MoE block's independent calls run together (owner: "Yes,
  implement it"); committed locally, not pushed.**
  - `Pass::concurrent` and `Pass::barrier` (gpu.rs); `Kernel::writes`; each call in a
    section checked at encode time; three levels in the MoE block (mod.rs);
    `MetalBackend::set_concurrency` (hidden) to switch it off.
  - Proved:
    - the workspace's tests: 454 passed, 0 failed, 47 ignored;
    - concurrent against serial bit for bit (`the_concurrent_moe_gives_the_serial_bits`);
    - both allocation tests;
    - the logits recording: 152 cases, 0 mismatched against 1055b63;
    - clippy 1.100.1;
    - mutations M330, M336 and M344–M361 all caught;
    - local CI on 0a005ee: the engine passed (macOS 488 passed / 0 failed / 48 ignored,
      Linux 424 / 0 / 50); the repository passed (linux-test 493, macos-test 514, the
      engines' 4 each, desktop 32, licenses ok).
  - "As implemented" and what the review found: section 14 of
    `docs/STAGE8_MOE_OVERLAP_DESIGN.md`.
  - How to resume: `scripts/mutation-check.py 330 336 $(seq 344 361)`, alone, about 40
    minutes. The real run is `steps-real-qwen4.py` with `compare-real-qwen4.py`.

- **2026-12-15, design: run the shared expert beside the routed experts (owner: "Yes,
  design it"); the design committed locally.**
  - `docs/STAGE8_MOE_OVERLAP_DESIGN.md`:
    - checked concurrent sections in `Pass`, with levels and barriers;
    - each kernel's write set, proved by a shader-source parse and canary runs;
    - three levels in the MoE block;
    - an on/off switch for comparing one build with itself.
  - Measured (synthetic, Qwen4 shapes): about 42 µs a layer saved; encoder switches free;
    barriers on named buffers not selective.

- **2026-12-15, where a step's time goes (owner: "Profile step time"); measured, no code
  changed; the record committed locally, not pushed.**
  - Of the 18.3 ms of GPU time a step (estimates; the method's limits are written down):
    - the Q8_0 products 5.3–7.0 ms; the expert products 3.1–4.7 ms; the output head
      1.46 ms;
    - `moe_shared_gate`, `delta_rule`, `moe_route` and `delta_l2` 4.6–5.0 ms;
    - 618 small calls about 0.7 ms.
  - Outside the GPU, 3.2 ms a step: the harness's `top_two` 0.65–0.76 ms; about 2 ms
    unexplained.
  - The candidates, with what each would save, are in MODEL_SUPPORT_PLAN.md, "Stage 8:
    where a step's time goes". The tests and raw output are in
    `docs/STAGE8_STEP_MEASUREMENTS.md`.
  - **Waiting for the owner:** which to do. Only "give `moe_shared_gate` the chunked
    order" changes bits.

- **2026-12-15, the small-batch matrix kernels reserve only the threadgroup memory they
  use (owner: "Yes, implement it"); committed locally, not pushed.**
  - `Grid::Shared` sets the length per call; same bits (new widest-row test against the
    documented order, 160-case recording 0 mismatched); 443 tests pass; clippy clean;
    mutations M110 and M337–M343 caught; mutation-check.py now sees failing should_panic
    tests.
  - The kernel alone: `attn_qkv_gate` 182 → 56 µs, the same as the 1 KiB build.
  - The real Qwen4 (10:02, Docker stopped and started again): 33 steps identical;
    32 steps 1.23 → 0.69 s (26 → 46 tokens/s), the prompt's GPU time 18.9 → 8.5 s, wired
    memory the same, swap flat.
  - **Pushed** (owner: "Yes, run and push"): GitHub's `claude/vortex-stage8` is at
    7bcc86a. Local CI passed on it: engine macOS 477 passed, Linux 424 passed; the
    repository's jobs all pass. The first CI run (on d9736a6) failed on two things from
    part A, fixed in 7bcc86a: `real_logits.rs` had parameters unused on Linux, and the
    Vulkan device step ran the Metal residency test, which needs VORTEX_RESIDENCY_DIR (now
    skipped there and run by hand).
  - This entry and the push's log line are committed locally after the push; not pushed.
  - **Waiting for the owner:** what to speed up next (the Q8_0 products, `delta_rule`, the
    prompt's 12 s outside the GPU); whether to open a pull request into main.
  - Details: MODEL_SUPPORT_PLAN.md, "Stage 8: why the Q8_0 matrix-vector kernel".

- **2026-12-15, the Q8_0 profile (owner: "Yes, profile Q8_0"); measured, no code changed;
  the record committed locally.**
  - The small-batch matrix kernels reserve 16 KiB of threadgroup memory per threadgroup
    whatever they use, which limits how many run on a GPU core. Compiled with 1 KiB they
    give the same bits:
    - a step's 412 Q8_0 calls take 12.5 → 5.3 ms;
    - the experts' products are 1.7–3.5× faster.
    - A sweep and a control show the time follows the memory reserved.
  - Details: MODEL_SUPPORT_PLAN.md, "Stage 8: why the Q8_0 matrix-vector kernel takes 41%".
  - The fix was made the same day (entry above).

- **2026-12-15, a faster `moe_shared_gate` (owner: "Yes, do it"); committed locally on
  `claude/vortex-stage8`, not pushed.**
  - The same serial fma chain, so the same bits. It now reads through threadgroup memory,
    16 columns ahead: 151 µs → 29 µs a call for one token, 131 µs → 52 µs for 512. Details:
    MODEL_SUPPORT_PLAN.md, "Stage 8: a faster `moe_shared_gate`".
  - Checks: workspace 437 passed, 0 failed; zero allocations; mutations M331 to M336
    caught; the review's two findings (both in the test) fixed.
  - **Real Qwen4** (owner: "Yes, run it"; Docker stopped, then restarted with both
    containers up): the 33 steps identical to part E's; 32 steps 1.34 s → 1.23 s (about
    26 tokens a second; 15 at part A). The matrix-vector products are now 78% of a step.
  - **Waiting for the owner:** the next step (the matrix-vector products, or part B);
    pushing (both local CI scripts first).

- **2026-12-15, a faster `moe_route` (owner: "Yes, moe_route first"); committed locally on
  `claude/vortex-stage8`, not pushed.**
  - One SIMD group per token instead of one thread. The probabilities, picks and weights
    are the same bits as before. GPU time per call: 996 µs → 25 µs for one token, 696 µs →
    34 µs for 512. Details: MODEL_SUPPORT_PLAN.md, "Stage 8: a faster `moe_route`".
  - Checks: workspace 436 passed, 0 failed; the recording bit for bit; zero allocations;
    mutations M323 to M330 caught; the review's one finding (a test case) fixed.
  - **Real Qwen4** (owner: "Yes, run it"; Docker stopped, then restarted with both
    containers up): the 33 steps identical to part E's; 32 steps 2.15 s → 1.34 s (about
    15 → 24 tokens a second); `moe_route` 40.4% → 2.2% of a step's GPU time.
  - **Waiting for the owner:** `moe_shared_gate` (now 12.3% of a step), which has the same
    shape; part B; pushing (both local CI scripts first).

- **2026-12-15, stage 8 parts A and D1 built (owner: "Yes, start A and D1"); committed
  locally on `claude/vortex-stage8`, not pushed.**
  - A1, the profile mode; A2, the residency experiment (a buffer over a mapped file is
    wired whole once a kernel reads any of it); D1, only the ranges kernels read are
    shared. Results and checks: MODEL_SUPPORT_PLAN.md, "Stage 8 parts A and D1".
  - The outline's D1 estimate was wrong (36 → 24 GB); the run wires 24.7 GB today, and D1
    makes it 23.8 GB on this file. Corrected in the outline.
  - Checks: workspace 434 passed, 0 failed; the 160-case recording bit for bit; zero
    allocations; mutations M312 and M318 to M322 caught; a review's six findings fixed.
  - **Real-file runs done** (owner: "Yes, run them"; Docker stopped, then restarted with
    both containers up): D1's 33 steps are identical to part E's; wired memory rose
    23.2 GiB for vortex and 23.4 GiB for llama.cpp. In a step, `moe_route` takes 40% of
    the GPU time; in a prompt, the experts' row-at-a-time products take 79%.
  - **Next (needs the owner's word):** part B (experts grouped by expert, in tiles); a
    faster `moe_route`, which the outline did not name (it would go in part C); pushing this branch (both local CI scripts first).
  - **How to resume:** the profile, `real_logits.rs` with `VORTEX_REAL_BACKEND=metal
    VORTEX_REAL_PROFILE=1 VORTEX_REAL_CHUNK=512`; the memory sample,
    `python3 -I scripts/memory-sample.py real_logits &` beside the run, under
    `scripts/swap-guard.sh`. Inputs: the id files listed in the stage 6 entry.

- **2026-12-15, stage 8 outline written (owner: "Write the stage 8 outline"); no code.**
  - In MODEL_SUPPORT_PLAN.md, "Stage 8 outline": parts A (measure), B (prefill), C (decode),
    D (memory: bind only what kernels read, then an expert cache, toward ≤16 GB), E (prefix
    reuse for recurrent models), F (MTP speculation), G (benchmarks).
  - Grounded in the code and the real file's header (experts 21.4 GB, tables 11.8 GB, the
    rest 2.4 GB). Its cost estimates are marked unverified until part A measures them.
  - **Waiting for the owner:** approval of A and D1, and the four decisions listed there.

- **2026-12-15, stage 7 parts A to E pushed (owner: "Yes, CI then push").**
  - Pushed 0c50df8 to the new branch `claude/vortex-stage7-gpu` (no force). It carries the
    stage 6 record commit f25907a and every stage 7 commit up to the Docker restart.
  - Local CI on 0c50df8, clean checkouts: engine CI PASS (macOS 465 passed, Linux 424, 0
    failed, 0 warning lines, Vulkan tests run); repository CI PASS (linux-test 493,
    macos-test 514, both engine e2e 4, desktop 32, licences ok; Windows not reproducible on
    a Mac). Records under `.git/ci-local/`.
  - This record commit is local and not pushed.
  - Docker is running again with both containers up (owner: "Yes, restart Docker").
  - **Next, waiting for the owner:** stage 8 (memory and speed; recommended first, given the
    gap to llama.cpp below), part F (Vulkan), IQ4_NL matrices (not needed by the real file).

- **2026-12-14 20:30, stage 7 part E done: the real Qwen4 runs on Metal (owner: "go ahead and
  stop the docker for now and do the thing").** Pushed with the entry above.
  - Docker Desktop is stopped (owner's word; in OPS_LOG). To undo: start Docker Desktop, then
    `docker start forma-workflows-n8n-1` (threatclaw-decoy restarts by itself).
  - Swap did not move in any run (2 GB guard). Short prompts: all three are the CPU's tokens.
    Long prompts: 2,100 and 7,957 tokens match the CPU fully ("4719"); 2,000 tokens matches
    30 of 32, then a three-way near-tie (log-probabilities within 0.016 of the CPU on
    average, 0.19 at most). Details: MODEL_SUPPORT_PLAN.md, "Stage 7 part E".
  - Speed against llama.cpp b13132 on Metal: prefill 62 against 1,216 t/s, decode about 15
    against 74 t/s; footprint 878 against 482 MB. Stage 8's work.
  - Inputs and outputs (scratchpad, not kept): the prompt and id files listed below, and
    `metal-real.jsonl`, `metal-long.jsonl`, `steps-dense-2000-metal.txt`,
    `llama-bench-metal.txt`.

- **2026-12-14 17:29, stage 7 part E on the real file: on hold (owner: "Hold the run").**
  - The owner chose to free memory first ("I'll free memory"). The check at 17:29 found
    14.5 GB free or reclaimable and swap at 14.8 of 16 GB, short of the ~40 GB the run needs.
    Docker's virtual machine had grown to 15.6 GB (it runs the owner's containers; not
    touched). The owner then said to hold the run. Nothing was run.
  - **To resume:** the owner frees memory (Docker included); check that about 40 GB is free
    and swap has room, then use the command below.

- **2026-12-14, stage 7 part E (owner: "Yes, run part E"): stopped, waiting for the owner.**
  - The first try was refused (IQ4_NL embeddings counted as a matrix); fixed, with a test.
  - The second try was stopped by the swap guard: swap grew 9.8 GB in 10 s while Metal made
    the 36 GB of weights resident, before the first token. Details: MODEL_SUPPORT_PLAN.md,
    "Stage 7 part E". Every run is in docs/OPS_LOG.md.
  - Committed locally with this entry: the fix, its test, the Metal switch in the two
    real-model tests, `scripts/swap-guard.sh`. Workspace 431 passed, 0 failed; fmt and clippy
    clean.
  - **Decision for the owner:** run again with more memory free (close programs first, or
    accept swap growing up to a limit), or leave the real file on Metal for stage 8.
  - **How to resume:** `GUARD_LOG=<log> scripts/swap-guard.sh cargo test --release -p
    engine-server --test real_qwen4 -- --ignored --nocapture` with `VORTEX_REAL_BACKEND=metal`,
    `VORTEX_QWEN4_MODEL=<first file of the set>` and `VORTEX_REAL_OUT=<out.jsonl>`. The CPU's
    outputs to compare with: stage 5's three short prompts and stage 6's long ones (the long
    prompts from `scripts/long-prompts-qwen4.py`).

- **2026-12-14, stage 7 parts A to D done on Metal (owner: "Yes, build A–D"), committed
  locally, not pushed.**
  - Branch `claude/vortex-stage7-gpu`: 55b8349 (A, Q5_K), e4bc83d (B, attention blocks),
    7c75e4b (C, experts), 36a2453 (D1, Qwen4's blocks), e5ea040 (D2, split sets), c475fbe
    (D3, sparse attention), and the record commit after them. Nothing is uncommitted.
  - Metal now runs every block the real Qwen4 has; Vulkan still refuses them by name.
  - Checks: fmt and clippy (Rust 1.100.1) clean; workspace 430 passed, 0 failed, 46 ignored;
    the 160-case logits recording bit for bit; 24 new or rewritten mutations, all caught
    (two tie tests added for the two the first run missed); zero allocations on Metal;
    the recurrent scheduler tests on Metal; Qwen2.5-0.5B speed within noise of stage 6.
    Details: MODEL_SUPPORT_PLAN.md, "Stage 7 parts A to D: done".
  - The real file's header: its 24 BF16 tensors are matrices, and BF16 already runs on
    Metal; IQ4_NL is only in the two tables looked up on the host. Nothing in its formats
    stops part E.
  - **Waiting for the owner:**
    1. Part E, the real Qwen4 on Metal (36 GB of weights mapped; a memory and swap check
       before each run).
    2. IQ4_NL matrices now or later (not needed by this file).
    3. Part F, Vulkan, and whether the real file on Vulkan waits for stage 8.
    4. Pushing: not approved. Both local CI scripts must pass on the head first. The stage 6
       record commit f25907a and the stage 7 commits are local.
  - **How to resume:**
    - mutations: `scripts/mutation-check.py $(seq 295 317) 37`, alone, about 35 minutes;
    - speed: release binaries of both commits built from `git archive` into
      `/Volumes/LLMarioBuild/stage6-bench` and `stage7-bench`, then alternating pairs of
      `vortex bench --backend metal` with the bench command under "How to resume" below;
    - the logits recording: `tests/logits_record.rs` with `VORTEX_LOGITS_MODE=check` and the
      recording made on 56e960c (its directory is in the stage 2 entry).

- **2026-12-14, stage 7 outline written, waiting for the owner's approval (no code).**
  - Branch `claude/vortex-stage7-gpu`, made from f25907a. The outline is
    MODEL_SUPPORT_PLAN.md, "Stage 7 outline": the new blocks on Metal first, then Vulkan.
    - A: Q5_K, and IQ4_NL if the owner wants it now.
    - B: attention blocks.
    - C: experts.
    - D: Qwen4's own blocks and split sets.
    - E: the real Qwen4 on Metal, on the owner's word.
    - F: the same kernels on Vulkan, on tiny models only.
  - **Decisions for the owner:**
    - approve A to D on Metal;
    - IQ4_NL now or later;
    - whether the real file on Vulkan waits for stage 8.
  - Nothing is built before the answer.
- **2026-12-14, stage 6 part E run (owner: "Yes, run part E"), committed locally, not pushed.**
  - The real Qwen4 past 2,048 tokens on the CPU, against llama.cpp `--no-repack`:
    - 2,000 tokens: 32 of 32 greedy tokens the same;
    - 2,100 tokens: 23 of 32, then a near-tie;
    - 7,957 tokens: 23 of 38. Vortex found the fact hidden at the start and answered "4719".
  - Following llama.cpp's tokens, chosen-token log-probabilities differ by 0.02 to 0.07 on
    average and 0.24 at most.
  - **Settled:** step 23 of the 7,957-token prompt (two candidates moved by 0.5 to 0.7) is
    not a fault of selection. With attention forced dense (`CpuBackend::with_dense_attention`,
    test-only, `VORTEX_REAL_DENSE=1`), vortex makes the same choice. Sparse vortex is closer
    to llama.cpp than dense vortex: a mean difference of 0.019 against 0.039.
  - Workspace: 415 passed, 0 failed, 46 ignored; fmt and clippy clean; mutation 294 caught.
  - **Pushed (owner: "Yes, CI then push"):** the new branch `claude/vortex-stage6-sparse`
    at 99344a8, which also carries stage 5's record commit 17e2eaf. No force.
    - Engine CI on 99344a8: macOS 449 passed, Linux 424 passed, 0 failed.
    - Repository CI on 99344a8: all six jobs pass.
    - The first engine CI run, on 5224ea3, failed. CI's clippy (Rust 1.100.1) refused two
      lints in stage 6 code that local clippy (1.92) let through; 99344a8 fixes them. Run
      `cargo +1.100.1 clippy` locally before each commit.
    - This record commit is local and not pushed.
  - **Next:** nothing is in flight. Stage 7 (the new blocks on Metal, then Vulkan) waits for
    the owner's word.
  - Details are in MODEL_SUPPORT_PLAN.md, "Stage 6 part E".
  - **How to resume part E:**
    1. `python3 -I scripts/long-prompts-qwen4.py <p.jsonl>`;
    2. `real_qwen4.rs` with `VORTEX_REAL_PROMPTS=<p.jsonl> VORTEX_REAL_CONTEXT=8192`;
    3. `llama-server ... --device none -ngl 0 --no-repack -c 8192`, then
       `scripts/compare-long-qwen4.py llama`, `ids` and `steps`;
    4. `real_logits.rs` with `VORTEX_REAL_PROMPT=@<ids> VORTEX_REAL_FOLLOW=@<follow>`.
- **2026-12-14, stage 6 parts A to D done and committed locally, not pushed.**
  - Branch `claude/vortex-stage6-sparse`, made from 17e2eaf: de6bee2 (A), e8adf1f (B and C),
    268a90a (D) and this record commit. Nothing is uncommitted.
  - Checks:
    - `cargo test --workspace`: 414 passed, 0 failed, 46 ignored; fmt and clippy clean;
    - 10 sparse mutations, all caught;
    - the stage 2 logits recording matches in all 160 cases.
    Details are in MODEL_SUPPORT_PLAN.md, "Stage 6 parts A to D: done".
  - **Waiting for the owner:**
    1. Part E: done, see the entry above.
    2. Pushing stage 5's record commit (17e2eaf) and stage 6 is not approved. Both local CI
       scripts must pass on the head first.
  - To re-record the sparse fixture, build `scripts/llamacpp-logits.c` (its header says
    how), then run `VORTEX_LLAMACPP_LOGITS=<tool> VORTEX_QWEN4_FIXTURE=write cargo test
    --release -p engine-backend --test llamacpp_parity record_the_qwen4_sparse_fixture --
    --ignored`. Without `VORTEX_QWEN4_FIXTURE` the same command checks the fixture.

- **2026-12-14, model support stage 5 parts A to D done and committed locally, not pushed.**
  - Branch `claude/vortex-stage5-serve` in the worktree `kind-easley-68624b`: 5a9e489 (A,
    Q5_K and IQ4_NL on the CPU), 7809280 (B, the tokenizer from the GGUF's vocabulary),
    a03c34e (C, Qwen4's chat format), 4f1e0c4 (D, serving models with recurrent state),
    d418692 (record), ad974b6 (split sets) and the record commit after it. Nothing is
    uncommitted.
  - Checks: fmt and clippy clean; `cargo test --workspace` 399 passed, 0 failed, 42
    ignored; 13 mutations caught; the stage 2 logits recording matches in all 160 cases.
    Details and what changed from the outline are in MODEL_SUPPORT_PLAN.md, "Stage 5 parts A
    to D: done".
  - Split GGUF sets now run on the CPU (owner: "Read split models"; ad974b6, local). The
    checks are in MODEL_SUPPORT_PLAN.md, "Split GGUF sets on the CPU: done".
  - Part E run on 2026-12-14 (owner: "Yes, run part E", then "Yes, rerun it"). Vortex
    chooses the same tokens as llama.cpp on all three prompts: the two chats in the first
    run (23 and 32 tokens), and text-colours when llama.cpp is rerun with `--no-repack` (23
    tokens). There the per-step log-probabilities differ by 0.05 on average, 0.29 at most. The
    split seen first came from llama.cpp's repacked kernels. One chat through `vortex serve`
    answered correctly. Details are in MODEL_SUPPORT_PLAN.md, "Stage 5 part E".
  - The first llama.cpp run (with repacking) pushed swap to 36.3 GB, leaving 6.7 GB free on
    the internal disk's VM volume (OPS_LOG, 08:12). Use `--no-repack` for llama.cpp runs on
    this Mac.
  - **Waiting for the owner:**
    1. The dropped `</think>` in replies (stage 10, or sooner).
  - Both local CI scripts passed on d1706ef on 2026-12-14 (engine: macOS 436 and Linux 411
    passed, 0 failed, Vulkan tests run; repository: all six jobs). Pushed on the owner's word
    ("Yes, CI then push") as the new branch `claude/vortex-stage5-serve`, with this record
    commit.
  - How to rerun part E: `VORTEX_QWEN4_MODEL=<part 1> VORTEX_REAL_OUT=<out.jsonl> cargo test
    --release -p engine-server --test real_qwen4 -- --ignored --nocapture`, and
    `crates/engine-backend/tests/real_logits.rs` for per-step log-probabilities (its header
    says how). The llama.cpp side is `llama-server --device none -ngl 0 -c 2048` and
    `/completion` with the prompt ids, `temperature` 0 and `n_probs` 2.
  - How to rerun the checks:
    - the reference check of the template: extract the file's template (header only), then
      `llama-server -m <qwen2.5-0.5b gguf> --jinja --chat-template-file <it> --port <free>`
      and POST the messages of `qwen4_renders_as_its_template_does` to `/apply-template`;
    - the real-file tests: `VORTEX_QWEN4_MODEL=<part 1>` and `VORTEX_LLAMA_TOKENIZE`,
      `VORTEX_GGUF_VOCABS` for `crates/engine-server/tests/gguf_tokenizer.rs` (header and
      vocabulary only, never the weights).
- **2026-12-14, model support stage 4 (the Qwen4 recipe) done and pushed (branch `claude/vortex-stage4-qwen4`, made from 3540e34 in the worktree
  `kind-easley-68624b`).** Owner: "Yes, start stage 4", then "Yes, build it" to the outline,
  which pulled two parts of stage 5 forward (state slots in the batch; KV for the attention
  layers only). What it adds, what changed from the outline and the proofs are in
  MODEL_SUPPORT_PLAN.md under stage 4 ("Done").
  - Checks on the working tree: fmt and clippy `-D warnings` clean; `cargo test --workspace`
    382 passed, 0 failed, 39 ignored; the llama.cpp harness passes for both tiny Qwen4 layouts
    and the five earlier models (largest difference 3.6e-6); mutations 270 to 284 all caught,
    sources restored; the logits recording matches stage 2 in all 160 cases; speed unchanged.
  - How to rerun the Qwen4 harness and rewrite its fixture: build `scripts/llamacpp-logits.c`
    as its header says (against `/Volumes/ARGUS5/AIPROJECTS/llama.cpp-b13132`), then
    `VORTEX_LLAMACPP_LOGITS=<binary> cargo test --release -p engine-backend --test
    llamacpp_parity -- --ignored --nocapture`; add `VORTEX_QWEN4_FIXTURE=write` to rewrite
    `tests/fixtures/qwen4-llamacpp.f32` (only after a deliberate change to the tiny model).
  - The real Qwen4's Q5_K and IQ4_NL tensors are not CPU formats yet. Decided by the owner
    on 2026-12-14 ("Yes, option 1"): stage 5 adds Q5_K to the CPU matrix kernels and lets
    the IQ4_NL embedding tables load for lookups (MODEL_SUPPORT_PLAN.md, stage 5,
    "CPU formats").
  - Both local CI scripts passed on 44cd841 on 2026-12-14 (engine: macOS 416 and Linux 391
    passed, 0 failed, Vulkan tests run; repository: all six jobs). Pushed on the owner's word
    ("Yes, CI then push") as the new branch `claude/vortex-stage4-qwen4`, with this record
    commit (3540e34, the record of the stage 3 part B push, goes out with it).
  - Stage 5 outline written on 2026-12-14 (owner: "Yes, write outline") in
    MODEL_SUPPORT_PLAN.md, "Stage 5 outline", on the new local branch
    `claude/vortex-stage5-serve` (from 3bf7d51). No code yet. It corrects the CPU formats
    item: Q5_K needs only the format check, because the CPU decodes rows before multiplying.
    It also found that Qwen4's chat template would be taken for plain ChatML today.
  - The outline was approved on 2026-12-14 ("Yes, build it"); parts A to D are done (above).
- **2026-12-13, model support stage 3 part B done and pushed (branch
  `claude/vortex-stage3-part-b`, made from ca0540c in the worktree `kind-easley-68624b`,
  whose `vortex-engine/target` links into `/Volumes/LLMarioBuild/kind-easley-68624b`).**
  Owner: "start next", then "Yes, build it" to the outline. What it adds is in
  MODEL_SUPPORT_PLAN.md under stage 3 ("Part B done"): IMRoPE and partial rotation, gated
  attention, the gated delta net, hyper-connections and PLE as tested CPU functions, not yet
  called by the forward pass (stage 4 wires them).
  - Checks on the working tree: fmt and clippy `-D warnings` clean; `cargo test --workspace`
    373 passed, 0 failed, 37 ignored; mutations 252 to 269 (`scripts/mutation-check.py
    $(seq 252 269)`) all caught, sources restored (checksums match); the logits recording
    matches stage 2 in all 160 cases (60,104,576 logits, CPU, Metal, Vulkan).
  - Real Qwen4 values from `vortex inspect` (header only): IMRoPE on 64 of 256 dimensions,
    sections [11, 11, 10, 0]; delta net 16 key / 32 value heads of 128; 4 streams, rank 256;
    PLE in layer 1, 16 heads of 128, n-grams up to 3, convolution 4.
  - The stage 2 logits recording is in the old session's scratchpad
    (`/private/tmp/claude-501/s/862382061661/scratchpad/logits-56e960c`); if it is gone,
    record on ae31230 and check here.
  - Both local CI scripts passed on 634f6d7 on 2026-12-13 (engine: macOS 407 and Linux 382
    passed, 0 failed, Vulkan tests run; repository: all six jobs). Pushed on the owner's word
    ("Yes, CI then push") as the new branch `claude/vortex-stage3-part-b`, with ca0540c and
    this record commit (01924fc, the record of the part A push, goes out with it).
  - Next: stage 4 (the Qwen4 recipe) only when asked.
- **2026-12-13, model support stage 3 part A done, committed locally, not pushed (branch
  `claude/vortex-stage3-blocks`, made from d862b3a on the owner's word "create another branch
  to start the next part").** What it adds, with proof, is in MODEL_SUPPORT_PLAN.md under
  stage 3: the llama.cpp parity harness for any recipe, the norm moved out of the blocks
  (`Connect`, `Head`), query and key norms, wider query heads, mixtures of experts on the CPU,
  and the `qwen3`/`qwen3moe` recipes (GGUF only; Metal and Vulkan refuse them by name).
  - Checks on the working tree: fmt and clippy `-D warnings` clean; `cargo test --workspace`
    350 passed, 0 failed, 37 ignored; the logits recording matches stage 2 in all 160 cases;
    the harness passes for llama, qwen2, qwen2-tied, qwen3 and qwen3moe (largest difference
    3.6e-6); 12 new mutations (240 to 251) all caught; speed unchanged.
  - The shared expert of the outline was left out (untestable until Qwen4's recipe, stage 4).
  - How to rerun the harness: build `scripts/llamacpp-logits.c` as its header says, against
    `/Volumes/ARGUS5/AIPROJECTS/llama.cpp-b13132` (its `build/` has the static libraries), then
    `VORTEX_LLAMACPP_LOGITS=<binary> cargo test --release -p engine-backend --test
    llamacpp_parity -- --ignored --nocapture`.
  - The stage 2 logits recording used for the bit-identical check lives only in the session
    scratchpad (229 MB); to redo the check, record on ae31230 and check on this branch
    (`tests/logits_record.rs` says how).
  - Both local CI scripts passed on 1d0df63 on 2026-12-14 (engine: macOS 384 and Linux 359
    passed, 0 failed, Vulkan tests run; repository: all six jobs). Pushed on the owner's word
    ("Yes, CI then push") as the new branch `claude/vortex-stage3-blocks`, with d862b3a and
    this record commit.
  - Next: stage 3 part B (partial rotation and IMRoPE, gated attention, the delta net,
    hyper-connections, PLE), only when asked.
- **2026-12-13, model support stage 2 done (branch `claude/vortex-model-support`).** Both
  local CI scripts passed on c426b5a (engine: macOS 376 and Linux 351 passed, 0 failed, Vulkan
  tests run; repository: all six jobs). Pushed on the owner's word ("Yes, CI then push") with
  this record commit. The forward pass is now a list of blocks:
  `Layer { mixer, ffn }` and the `dense` recipe (`recipe.rs`). The CPU, Metal and Vulkan
  backends loop over it. Details and proof are in MODEL_SUPPORT_PLAN.md, stage 2. In short:
  160 cases of logits are bit-identical to 56e960c, the check fails when the code is
  perturbed, and speed is unchanged. Also:
  - `scripts/mutation-check.py`: five CPU patterns followed the code; #30 (Q4_K's minimum)
    matched twice after stage 1 added Q5_K and is now unique. Four new mutations (236 to 239)
    cover the Q5_K fifth bit and minimum, IQ4_NL's nibble order and the split part. All 41
    mutations of the changed files are caught. #238 at first was not: stage 1's `iq4_nl_block`
    test put the same code in both nibbles of every byte. It is fixed.
  - Checks on the working tree: fmt and clippy `-D warnings` clean; `cargo test --workspace`
    342 passed, 0 failed, 36 ignored.
  - Rerunning the logits check: `VORTEX_LOGITS_DIR=<dir> VORTEX_LOGITS_MODE=record` on the
    commit before a change, then `check` on the change, with `VORTEX_TEST_MODEL` and
    `VORTEX_VULKAN_LOADER` set (the test's header says so).
  - Next: stage 3 (new CPU blocks and a parity harness for any recipe) only when asked.
- **2026-12-13, model support stage 1 done (branch `claude/vortex-model-support`, from
  8bf82d0).** Both local CI scripts passed on 40478ef on 2026-12-13 (engine: macOS 374 and
  Linux 349 passed, 0 failed, Vulkan tests run; repository: all six jobs). Pushed on the
  owner's word ("Yes, CI then push"), with this record commit. What it adds:
  - `engine-weights` opens split GGUF sets from their first part (`-00001-of-0000N.gguf`):
    `TensorEntry`/`TensorView`/`ExpertSlice` record the part; a missing, mismatched or later
    part, a duplicate tensor or a wrong `split.tensors.count` is refused by name
    (`tests/split_set.rs`, 10 tests).
  - The CPU decoder reads Q5_K and IQ4_NL. Checked bit-identical to llama.cpp b13132's ggml
    on 21,504 values of real Qwen4 rows (`tests/dequant_reference.rs`, ignored by default;
    `scripts/dequant-reference.c` writes its data and says how). A deliberate bug in the Q5_K
    high bit made it fail (3,094 values). `SUPPORTED_WEIGHT_DTYPES` is unchanged: Metal and
    Vulkan have no kernels for them yet.
  - `engine-core::qwen4::Qwen4Config` reads `qwen4exp` with llama.cpp's checks (7 tests on the
    real 35B metadata and 27 refusals). `ModelConfig::from_gguf` refuses `qwen4exp` naming
    stage 4; `ModelWeights` refuses split sets (backends address one mapping).
  - `vortex inspect --model FILE [--tensors]`: parts, configuration, formats, tensor table
    with offsets, and the loader's verdict. On the real Qwen4 set: 0.47 s, 39 MB footprint,
    912 tensors in 2 parts, 30 delta-net + 10 attention layers, "runs: no" naming stage 4.
  - Checks on the working tree: fmt clean, clippy `-D warnings` clean, `cargo test
    --workspace` 340 passed, 0 failed, 35 ignored.
  - Next: stage 2 (the list-of-blocks refactor, MODEL_SUPPORT_PLAN.md) only when asked.
- **2026-12-13, model support plan:** the Qwen4 plan of 2026-12-12 (ac5d364) was rewritten
  around shared building blocks with Qwen4 first ([MODEL_SUPPORT_PLAN.md](MODEL_SUPPORT_PLAN.md),
  finding 22). The same day it gained capability targets against Ollama and Unsloth
  (T1 to T6, and stage 10 for features). Committed locally; no code changed. Next: stage 1,
  on the owner's approval.
- Branch `claude/vortex-engine-llm-inference-d56b96`, based on `main` 9664ee1. **Origin has
  Phases 1, 2 and 3 (56f5cbe)**: Phases 1 and 2 (74bff0a) were pushed 2026-12-10 about 22:20
  PST; Phase 3's six commits (badbe74 the CPU reference; 5bc401d the llama.cpp check; 93b3eee
  the Metal backend; 4ffc18a the Vulkan backend; e8b13a8 the mutation check and the CI script;
  56f5cbe the record) were pushed 2026-12-11 06:25 PST (owner: "Yes, push"), without force,
  after both CI scripts passed on 56f5cbe. The record commit after it (f9710ad) went out with
  the Phase 4 push, below. No pull request is open; the branch is not merged into `main`.
- **Phase 3's work is done** (owner, 2026-12-10: "Yes, start Phase 3"): the `ComputeBackend`
  trait, the CPU reference (scalar and NEON), its integration with the Phase 2 cache, the
  check against llama.cpp on two real models, the Metal backend, the Vulkan backend, parity
  tests of both against the CPU reference, the mutation check (36 mutations, all noticed) and
  CI on e8b13a8 and on 56f5cbe (both legs pass). Not written: AVX-512 (finding 13).
- **Gate 3: passed, exceptions recorded** (owner, 2026-12-11, asked with the evidence in
  front of them: "Passed, exceptions recorded"). The parity tests pass for Metal and for
  Vulkan (on MoltenVK and on Mesa's software driver), with half-float and with `f32` keys
  and values, at every prefill and decode step: largest difference 5.4e-4. The exceptions,
  which stay open as known limits: on two real 24-layer models the half-float difference is
  3.2e-3 to 7.0e-3, above 1e-3, with the same token chosen at every step (finding 10); Vulkan
  has run on no vendor GPU driver and on no transfer-only queue (finding 8); the CPU
  reference has no AVX-512 path (finding 13).
- **Phase 4's work is done and pushed** (owner, 2026-12-11: "Yes, start Phase 4", then "Yes,
  push"): all seven steps of the plan under "In flight". **Origin has the branch at f3fd0d0**
  since 2026-12-11 10:49 PST: twelve commits, pushed without force after both CI scripts
  passed on ea3cbf0, the last code commit (f9710ad the Phase 3 push record; 46de93f, dc9f388,
  989ed70, 8f70773, 3c69e23, e86201d, 1c2bebb the seven steps; e345c64 the mutation check and
  CI steps; b1267ec a record; ea3cbf0 what the first run on Linux found; f3fd0d0 a record).
  `git ls-remote` shows the branch at f3fd0d0 and `main` unchanged at 9664ee1. **Local, not
  pushed:** 1327f8f (the record of that push, documents only), 7438c6a (the gate verdicts,
  `scripts/bench-llamacpp.py` and the benchmark record), b07655e (finding 22, Qwen4),
  9af1007 (**code**: the Metal attention kernel in segments, speed step 1), baed842 (its
  record), 3e901a8 (**code**: the Metal matrix kernels, speed steps 2 and 3), 848f2ea (its
  record), 2ace16f (**code**: the default KV pool size, speed step 4), f9b6328 (its record),
  9e15322 (**code**: the Metal matrix kernels again, for decode), cc50a7c (its record),
  e2a9a82 (**code**: the Metal norm and attention kernels, for decode) and the record commit
  after it (718a394), then the record of the CI run below. They go out with the next
  approved push, after both CI scripts on the head. **`vortex-engine/scripts/ci-local.sh`
  passed on 718a394** (2026-12-11 15:17 to 15:19 PST, clean checkout, Rust 1.100.1), which
  holds all five code commits: macOS 321 passed, 0 failed, 26 ignored (49 suites), Vulkan
  tests run on MoltenVK; Linux 294 passed, 0 failed, 29 ignored (48 suites), Vulkan tests
  run on Mesa's software driver; 0 warning lines on both. Record: `<git common
  dir>/ci-local/vortex-718a3944527cc09d53c816107ba2d31f69791c62.pass`. The commit after it
  changes documents only. **The repository's `scripts/ci-local.sh` has not run** on these
  commits; it runs before the push.
- **Gate 4** ("End-to-end integration test serves 8 concurrent streaming requests sharing a
  4k-token system prompt, verifying prefix-cache hits and clean shutdown"): **the test passes**
  on the CPU and Metal backends (macOS; CPU also on Linux) and on Vulkan through MoltenVK. It
  cannot run on Mesa 22.3's software Vulkan driver, which computes no context that long
  (finding 21); the engine refuses there instead of answering wrongly.
- **CI on ea3cbf0: both scripts pass** (see "Step 7" under "Done and verified"). The push
  redeployed nothing: the GitHub workflows run on pushes to `main` or `beta` and on pull
  requests, and this branch has no pull request.
- **Gate 4: passed, with Vulkan proven on MoltenVK only** (owner, 2026-12-11: "Passed,
  MoltenVK only"; finding 21 stays open as a known limit of the CI image's driver). No phase
  follows Phase 4 in the specification.
- **After Phase 4** (owner, 2026-12-11: "start item 1 and then item 2, starting with the
  llama.cpp benchmark"): item 1 was the two verdicts above; item 2 is making the engine fast,
  beginning with a like-for-like benchmark against llama.cpp. See "After Phase 4: speed".
- **Speed step 5 is done and committed locally** (owner, 2026-12-11: "Vulkan next", then
  "Do the barrier tracking too"): ef35195 (**code**: the Vulkan kernels for decode, and
  memory barriers only between commands that need an order) and the record commit after
  it. See "Step 5" under "After Phase 4: speed". Not pushed; no push has been proposed for
  any commit after f3fd0d0. **`vortex-engine/scripts/ci-local.sh` passed on b01c5c0**
  (2026-12-11 18:00 to 18:03 PST, clean checkout, Rust 1.100.1), the record commit right
  after ef35195: macOS 341 passed, 0 failed, 35 ignored (49 suites), Vulkan tests run on
  MoltenVK; Linux 316 passed, 0 failed, 38 ignored (48 suites), Vulkan tests run on Mesa's
  software driver; 0 warning lines on both. Record: `<git common
  dir>/ci-local/vortex-b01c5c076928b174af6490ebaca77c485d1743c5.pass`. The commit after it
  changes documents only. The repository's `scripts/ci-local.sh` has not run on these
  commits and runs before the push.
- **Speed step 6 is done and committed locally** (owner, 2026-12-12: "Step 6 next"): 1def7c9
  (**code**: the CPU backend on several threads), its record commit, d73836f (**code**: idle
  threads yield and a processor is left free, after the local CI's Linux leg failed) and
  the record commit after that. **`vortex-engine/scripts/ci-local.sh` passed on 2a9963e**
  (2026-12-12 12:56 to 12:58 PST by the script's clock, clean checkout, Rust 1.100.1), that
  record commit: macOS 352 passed, 0 failed, 35 ignored (49 suites); Linux 327 passed, 0
  failed, 38 ignored (48 suites); Vulkan tests run on both, 0 warning lines. It had failed
  on 8b74c87 (see "What the local CI found"). One passing run does not settle finding 26.
  The commit after 2a9963e changes documents only. The repository's `scripts/ci-local.sh`
  has not run on these commits and runs before the push. See "Step
  6" under "After Phase 4: speed". Not pushed. `vortex-engine/scripts/ci-local.sh` on the
  head is recorded in the commit after the record commit.
- **Finding 26 is fixed in the tests** (owner, 2026-12-12: "Yes, fix them"): one commit
  changing only `crates/engine-server/tests/http.rs`; see finding 26. Not pushed.
  **`vortex-engine/scripts/ci-local.sh` passed on cc66125** (2026-12-12 16:40 to 16:43 PST,
  clean checkout, Rust 1.100.1): macOS 353 passed, 0 failed, 35 ignored (49 suites); Linux
  328 passed, 0 failed, 38 ignored (48 suites); Vulkan tests run on both, 0 warning lines.
  Record: `<git common dir>/ci-local/vortex-cc6612535bbed4fe441ceeeb5d3be58bf496e8c0.pass`.
  The commit after it changes documents only. The repository's `scripts/ci-local.sh` has
  not run on the local commits and runs before the push. A third timing-dependent failure, in `a_full_queue_answers_429`, was seen once in 500
  Linux runs: finding 27, **fixed in the test** (owner, 2026-12-12: "Yes, fix it") in the
  commit that holds this line, which changes only `tests/http.rs`. Not pushed.
  **`vortex-engine/scripts/ci-local.sh` passed on b97fc3b** (2026-12-12 16:59 to 17:02 PST,
  clean checkout, Rust 1.100.1): macOS 353 passed, 0 failed, 35 ignored; Linux 328 passed,
  0 failed, 38 ignored; Vulkan tests run on both, 0 warning lines. Record: `<git common
  dir>/ci-local/vortex-b97fc3bfcb2c239d49ae0a82b6480e282b7dd3bc.pass`. The commit after it
  changes documents only.
- **Both CI scripts have passed on the local commits** (owner, 2026-12-12: "Yes, run it"):
  the repository's `LLMARIO_CI_NO_PULL=1 scripts/ci-local.sh` passed on 2464f7b (2026-12-12
  17:17 to 17:20 PST, clean `git archive`): linux-test 493 passed, macos-test 514 passed (1
  ignored), linux-engine and macos-engine 4 passed each, macos-desktop node 32 passed,
  licenses ok; 0 failed. Record: `<git common dir>/ci-local/2464f7b7d995e61d92fa44fd4772cb4bb27c78e7.pass`.
  That script does not build `vortex-engine/` (its own workspace); the engine's script
  passed on b97fc3b, the last code commit. The commit after 2464f7b changes documents only.
  A push of this branch triggers no workflow (`ci.yml`, `engine.yml`, `windows.yml` run on
  `main`, `beta` or pull requests; this branch has none) and deploys nothing. **Pushed 2026-12-12
  17:34 PST** (owner: "Yes, push"): 28 commits, f3fd0d0..39a2121, without force;
  `git ls-remote` shows the branch at 39a2121 and `main` unchanged at 9664ee1. The record
  commit after 39a2121 is local and goes out with the next approved push.
- Nothing uncommitted at this commit. The build image is **attached** (since 2026-12-10 22:59
  PST) and was left attached; `hdiutil detach /Volumes/LLMarioBuild` detaches it.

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

### Phase 2: paged KV cache and protocol

Owner's decisions for this phase (2026-12-10: "go with your recommendations for three picks an
start phase 2"), which settle the first three "open decisions" of the Phase 1 record:

1. **Direct I/O is used for the KV spill file only.** Model weights stay memory-mapped as in
   Phase 1, so the zero-copy mapping that Metal uses is untouched. Timed against buffered I/O
   below.
2. **The block hash is XXH3-128, as specified, with a salt mixed in.** One user: the fixed
   `HashDomain::SINGLE_USER_SALT`. A shared server gives each user a secret salt, and caches
   with different salts share nothing.
3. **Blocks are 16 tokens by default; 32 is a setting** (`KvConfig::block_tokens`).

| Piece | Where | Proved by |
|---|---|---|
| Lock-free SPSC ring (Lamport; cache-padded counters; capacity rounded up to a power of two) | `engine-proto/src/spsc.rs` | 6 unit tests; `tests/two_threads.rs`: 2,000,000 values through a 64-slot ring arrive once and in order |
| `ExecutionBatch`, `ExecutionResult` (the fields of §5.2), row layout, `push_row`, `validate` | `engine-proto/src/batch.rs` | 6 unit tests; `two_threads.rs`: batches and results recycled between two threads keep their buffers |
| `EngineError::KvExhausted`, `EngineError::Protocol` | `engine-core/src/error.rs` | 1 unit test extended |
| `BlockMeta`: 64 bytes, align 64, every offset of §5.1 asserted at compile time | `engine-kv/src/meta.rs` | const assertions, 3 unit tests |
| Chained, salted XXH3-128 | `engine-kv/src/hash.rs` | 6 unit tests, one against the published XXH3-128 of the empty input |
| Prefix index (fixed size, open addressing, backward-shift deletion) | `engine-kv/src/index.rs` | 3 unit tests, one against a `HashMap` model |
| Leaf-first LRU heap per tier (depth descending, then tick ascending) | `engine-kv/src/heap.rs` | 3 unit tests |
| Aligned pools, `Tier0Store`, `HostTier0` (unified, and a stand-in for device memory) | `engine-kv/src/pool.rs` | 6 unit tests |
| `kv_cache.bin`: 4 KiB header, 4 KiB-aligned slots, Direct I/O, locked, refuses foreign files, deleted with its owner | `engine-kv/src/io/mod.rs` | `tests/io_engines.rs` (5 tests) |
| I/O engines: thread pool (`pread`/`pwrite`), `io_uring` (Linux) | `engine-kv/src/io/threadpool.rs`, `uring.rs` | `tests/io_engines.rs`; the `io_uring` tests are `#[ignore]`d and were run by hand (below) |
| `KvCache`: sequences, prefix sharing, merge at seal, copy-on-write, forks | `engine-kv/src/cache.rs` | `tests/gate2_sharing.rs` (8 tests) |
| Tiers, eviction, NVMe spill and restore, watermarks | `engine-kv/src/tiering.rs` | `tests/gate2_nvme.rs` (13 tests) |
| `KvCache::audit`: every slot, pin, index entry and heap entry recomputed and compared | `engine-kv/src/audit.rs` | used after every step of the stress tests |
| No allocation after construction | whole crate | `tests/zero_alloc.rs`: a counting allocator, 30,000 loop steps, twice |
| Direct I/O against buffered I/O | `engine-kv/examples/spill_bench.rs` | run by hand, results below |

**Gate 2** ("Stress tests prove 0 leaked blocks, prefix deduplication on shared prompts, and
bit-exact KV round-trip through NVMe spill/restore").

On the commit, with `VORTEX_CI_CACHE=/Volumes/LLMarioBuild/vortex-ci vortex-engine/scripts/ci-local.sh`
(source from `git archive`, Rust 1.100.1, 2026-12-10 21:09 PST):

- 82ede8f: macOS arm64 PASS, 126 passed, 0 failed, 0 ignored; Linux arm64 (Docker) PASS, 125
  passed, 0 failed, 4 ignored (the four `io_uring` tests); fmt and clippy clean and 0 warning
  lines on both. This is the run that proves Gate 2. Per crate on macOS: engine-core 24,
  engine-weights 32, engine-proto 15 (12 unit, 3 `two_threads`), engine-kv 55 (21 unit, 13
  `gate2_nvme`, 8 `gate2_sharing`, 7 `gate2_stress`, 5 `io_engines`, 1 `zero_alloc`). Linux runs
  one test macOS does not (`io_uring_is_never_silently_replaced`) and lacks two that are for
  macOS only.
- On Linux the tests use real `O_DIRECT` (the container's file system accepts it) and the
  thread-pool engine.
- **`io_uring`, run by hand on 6f0d397** (2026-12-10 22:16 PST; owner: "Yes, test and push"): the
  four ignored tests in a one-shot container of the CI image (Rust 1.100.1, Linux 6.12.54 arm64)
  with no network and `--security-opt seccomp=unconfined`: **4 passed, 0 failed**
  (`round_trip_io_uring`, `io_uring_unified_memory_with_nvme`,
  `io_uring_device_memory_with_host_tier_and_nvme`, `io_uring_direct_and_buffered_io`). Control:
  the same command without the seccomp option fails all four with "cannot set up a ring of 8
  entries: Operation not permitted", so the passing run did use `io_uring` and nothing fell back.
  Log: `<git common dir>/ci-local/vortex-6f0d397-io_uring.log`. The command is in "How to
  resume". This is not part of either CI script.
- The commit that carries this record adds documents and `scripts/mutation-check.py` only. The
  CI script is run on it after it is made; `<git common dir>/ci-local/vortex-<sha>.pass` for the
  head of the branch means that run passed.
- On the working tree before the commit, macOS arm64, Rust 1.92.0: `cargo fmt --all -- --check`
  clean, `cargo clippy --workspace --all-targets -- -D warnings` no warnings, `cargo test
  --workspace` 126 passed and 0 failed, `cargo doc` with `-D warnings` clean for the three crates
  this phase touched. The engine-kv tests were run three times in a row with the same result.

How each part of the gate is shown:

- **0 leaked blocks.** `tests/gate2_stress.rs`: 2,500 random operations (begin on shared and
  unshared prompts, prefill chunks, decode tokens, forks, releases, preemptions, maintenance,
  polling) for each of 4 seeds, in 6 configurations: unified memory with and without NVMe,
  32-token blocks with buffered I/O, device memory with a host tier with and without NVMe, and an
  I/O depth of 1. `KvCache::audit` runs after every operation. At the end everything is released
  and `audit_empty` requires every slot of every tier free, no block record in use, the index and
  heaps empty. Each configuration also asserts that the paths it exists for were taken (spills,
  restores, instant drops, tier-1 moves, copy-on-write, merges).
- **Prefix deduplication.** `tests/gate2_sharing.rs`: 8 requests sharing a 4,096-token prompt
  hold the same 256 blocks (`ref_count` 8, the same tier-0 slots), 280 blocks in all where 2,072
  would be needed without sharing; the same when all 8 prefill at once (1,792 blocks merged at
  seal); only equal prefixes share (a changed token, a shifted prefix); different salts share
  nothing.
- **Bit-exact NVMe round trip.** `tests/gate2_nvme.rs`: every block of five sequences is spilled;
  `kv_cache.bin` is read through a second descriptor and each block compared byte for byte at its
  `nvme_lba` (4 KiB-aligned, padding included); tier 0 is overwritten with other data; the
  sequences are restored and every token's bytes compared again. Direct and buffered I/O, 16- and
  32-token blocks, unified memory and device memory through tier 1 and a staging buffer.
- KV contents are checked with a stand-in for the backend (`tests/common/mod.rs`): the bytes of a
  token are a pseudo-random stream seeded by a hash of the token's whole prefix, so a block shared
  with the wrong prefix, a tail written without being copied, or a block that came back changed
  is a byte mismatch.
- Invariant 4 (pinning): `pinned_blocks_are_never_evicted`, `prefetching_blocks_are_never_evicted`
  (reads held back while another sequence takes every other slot), and the audit, which fails on
  any pinned or prefetching block in an eviction heap.
- Invariant 5 (no silent fallback): a failed write leaves its block in RAM and is returned as an
  error; a failed read marks the sequences waiting for it `Failed`; `io_uring` that cannot start
  is an error naming the cause, never the thread pool instead; buffered I/O is used only when
  asked for and logs a `tracing::warn!`.

**Mutation check** (`scripts/mutation-check.py`): the code was broken in 17 ways, one at a time,
and the tests run each time. All 17 were noticed: two leaks, two pinning faults, copy-on-write
skipped, the hash ignoring its parent, the hash ignoring the salt, eviction order reversed,
restores read from the wrong offset, unaligned file offsets, demotion stopping at the wrong
watermark, a failed read and a failed write treated as successes, a miscounted mirror, an
allocation in the seal path, merging at seal disabled, and the ring accepting a value when full.
The first version of the merge mutation changed only what happens when two different prefixes
have the same 128-bit hash, which no test can produce, so nothing failed; it was re-aimed. That
guard (`cache.rs`, `seal_next` and `begin_sequence`: same hash, different parent) is therefore
not exercised by any test. The sources were restored and compared by checksum afterwards.

**What the zero-allocation test found.** The first blocking wait for I/O on a thread allocated
three times, inside `crossbeam-channel`'s blocking receive (a per-thread context made on first
use), and never again. The completion queue is now a vector of fixed capacity behind a mutex and
a condition variable that are used once at construction, and the test passes with 0.

**Direct I/O against buffered I/O** (`spill_bench`, 2 MiB blocks, depth 8, modes alternating,
medians; macOS, 2026-12-10). The machine was not free (a compute scaling check gave 9.6x where a
free machine gives about 11x, swap 19.9 of 21.5 GB used, another project's containers running),
so only the comparison between the two modes is meaningful, not the absolute speeds.

| Drive, run size | Mode | Write | Write + sync | Read back | File cache growth |
|---|---|---|---|---|---|
| External SSD (PCIe), 512 MiB x 3 rounds | direct | 5,186 MiB/s | 4,955 MiB/s | 5,682 MiB/s | 0 MiB |
| | buffered | 37,158 MiB/s | 2,985 MiB/s | 47,189 MiB/s | 512 MiB |
| Internal SSD, 128 MiB x 5 rounds | direct | 9,334 MiB/s | 2,258 MiB/s | 5,669 MiB/s | 0 MiB |
| | buffered | 23,453 MiB/s | 2,128 MiB/s | 45,159 MiB/s | 128 MiB |

A buffered write returns when the data is in the kernel's cache, so its "write" column is a
memory copy; "write + sync" is the comparable one, and there Direct I/O is as fast or faster.
Buffered reads are fast because every spilled byte is still in RAM (the last column): spilling a
block with buffered I/O frees no memory. That is the reason Direct I/O is the default for this
file.

**Licences and advisories** (`cargo deny --manifest-path Cargo.toml --config ../deny.toml check
advisories licenses bans sources`, cargo-deny 0.20.2, run by hand in `vortex-engine/`): licenses
ok, bans ok, sources ok, 106 third-party packages. The six crates this phase uses directly:
`xxhash-rust` 0.8.21 (BSL-1.0), `crossbeam-utils` 0.8.23, `crossbeam-channel` 0.5.17, `io-uring`
0.7.17, `libc` 0.2.191 (all MIT OR Apache-2.0), `tracing` 0.1.44 (MIT). Advisories fail: see
"Open findings" 2.

### Phase 3: compute backends (work done; Gate 3 is the owner's to call)

All in `crates/engine-backend` and `shaders/metal`. Commands are run in `vortex-engine/`, on
macOS 27.0.1 (Apple M4 Max), Rust 1.92.0, debug build unless it says release.

**The trait** (`src/lib.rs`). §5.3's five methods with their names and arguments, plus
`read_kv_block_async` (device to host: settles former finding 6), `copy_kv_slot` (copy-on-write
of a tail block), `execute_batch_into` (what the decode loop calls: `execute_batch` returns a
fresh result, which is an allocation per call) and `logits`. The two raw-pointer copies are
`unsafe fn`. `BackendOptions` fixes block size, KV element type and the largest batch, row
count and context, and every buffer is sized from it when a backend is built.

**The CPU reference** (`src/cpu`). One thread (several since 1def7c9, with the same bits:
see "Step 6"), `f32` activations, keys and values stored as
half floats (default) or `f32`. Kernels: plain Rust in index order (`SimdLevel::Scalar`) or
NEON (`SimdLevel::Neon`, the default on aarch64); asking for a level the build lacks is an
error. Weight formats: f32, f16, bf16, q4_0, q5_0, q8_0, q4_K, q6_K; any other is refused by
name when the model is opened. **bf16 and q5_0 are two more than the plan listed**: bf16 is
what Hugging Face Llama and Qwen safetensors files use, and q5_0 is what llama.cpp's Q4_K_M
falls back to for rows that are not a multiple of 256 (133 of the 170 matrices of
Qwen2.5-0.5B-Instruct Q4_K_M). Models: dense Llama-3 and Qwen-2.5, from GGUF or from
safetensors with `config.json`; rotary pairing follows the source (GGUF `llama` adjacent pairs,
GGUF `qwen2` and safetensors half-split). Greedy argmax only; a NaN logit is an error.

Proof, `cargo test -p engine-backend`:

- `tests/cpu_reference.rs` (10 tests): against a second implementation written for the tests
  (`tests/common`, `Oracle`: `f64`, no KV cache, everything recomputed for every token, its own
  rotary angles). Every weight format and both families, both KV element types, block sizes 16
  and 32, both file formats, tied output. Largest logit difference 1.4e-4 with half-float keys
  and values and 2.2e-6 with `f32` (tolerances 1e-3 and 1e-4; one more token moves the logits
  by 0.3 to 3.8). A prompt fed whole, in chunks or token by token leaves the same bytes in the
  pool and the same logits, bit for bit. Rows of a batch do not affect each other, bit for bit.
- `tests/kv_integration.rs` (5 tests): through the real `engine_kv::KvCache`. A 48-token
  prompt shared by four requests is computed once; forks copy their tail; blocks that went to
  the NVMe tier and came back give bit-identical logits; two conversations take turns through
  NVMe under tight watermarks.
- `tests/refusals.rs` (3 tests): every refusal and its message.
- `tests/zero_alloc.rs`: a counting allocator around 108 decode steps with prefill chunks,
  prefix hits, spills and restores: 0 allocations on the CPU backend.

**Against llama.cpp on real files** (by hand; `scripts/compare-llamacpp.py`, which documents
the reference set-up, and `examples/real_model.rs`). llama.cpp build 11146 from Homebrew, four
prompts, 25 greedy steps each, 2026-12-10:

| model | generated tokens | largest log-probability difference, `f32` KV | half-float KV |
| :--- | :--- | :--- | :--- |
| SmolLM2-1.7B-Instruct Q4_K_M (GGUF `llama`; q4_K, q6_K) | identical | 0.0004 | 0.006 |
| Qwen2.5-0.5B-Instruct Q4_K_M (GGUF `qwen2`; q5_0, q8_0, q4_K, q6_K) | identical | 0.0006 | 0.014 |

This is what validates the weight decoders and the rotary conventions, which the oracle shares
with the backend. It needed llama.cpp set to avoid its own rounding: its CPU path rounds
activations to 8 bits (differences up to about 1), and its GPU path decodes weights to half
floats when a graph has several tokens (up to 0.09), so the reference runs with
`-ngl 99 -np 1 -b 64 -ub 1 -fa off -ctk f32 -ctv f32`.

**The Metal backend** (`src/metal`, `shaders/metal/*.metal`; macOS only). The kernels are
compiled from source when the backend is built (`EngineError::ShaderCompile` if that fails):
`fused_rmsnorm_residual`, `rope_inplace`, `fused_dequant_gemv_<format>` for the eight formats,
`paged_attention_v1`, and `kv_store` and `swiglu`. The model file's mapping is the weights
buffer and the KV pool is a host allocation that is also the GPU's buffer (shared storage, no
copy), so the cache's tier-0 store is the same `HostKvStore` as on the CPU backend. Embedding
lookup and the argmax run on the host over shared buffers. Fast math is off, so a NaN reaches
the logits and is reported.

Proof:

- `cargo test -p engine-backend --lib metal` (4 tests): a kernel that does not compile and a
  kernel missing from the source are `ShaderCompile` errors naming it; memory that is not whole
  pages is refused; on this GPU the shader's integer half decoder, the GPU's own half
  conversion and its float-to-half rounding agree with the host's for all 65,536 halves, every
  tie, and 262,144 floats.
- `cargo test -p engine-backend --test metal_parity` (9 tests): Metal and the CPU reference
  run the same batches into their own pools; after every batch the logits of every decode row,
  the chosen tokens and the keys and values just stored are compared. Every weight format,
  both families, both KV element types, block sizes 16 and 32, safetensors, contexts up to the
  128th position, batches mixing prefill and decode rows, the real cache with NVMe spill and
  restore, and blocks copied in by the host. **Largest logit difference: 6.6e-6 with `f32` keys
  and values (bound 1e-4), 5.2e-4 with half floats (bound 1e-3, the gate's).**
- `cargo test --release -p engine-backend --test zero_alloc`: 0 allocations in the Metal
  decode loop. In a debug build the Objective-C bindings check every message's signature and
  that check allocates, so the Metal count is asserted in release builds only.
- Real files, `VORTEX_TEST_MODEL=<file> cargo test --release -p engine-backend --test
  real_model_parity -- --ignored --nocapture` (every logit, 13 steps): with `f32` keys and
  values 9.9e-5 (SmolLM2-1.7B) and 4.4e-5 (Qwen2.5-0.5B); with half floats 3.2e-3 and 5.5e-3,
  same token chosen at every step. See finding 10.
- Whole workspace, this commit's tree: `cargo fmt --all -- --check` clean,
  `cargo clippy --workspace --all-targets -- -D warnings` clean, `cargo test --workspace`
  175 passed, 0 failed, 1 ignored (the real-model test), `cargo doc` clean. **Not yet run on
  Linux, and neither CI script has run on a Phase 3 commit.**

**The Vulkan backend** (`src/vulkan`, `shaders/vulkan/*.comp`; every platform). `ash` with
the loader found at run time, `gpu-allocator` for device memory. The kernels are GLSL compiled
ahead of time to SPIR-V 1.6 by `scripts/build-shaders.sh` (glslang 12.0.0 in the CI image); the
`.spv` files are committed, `build-shaders.sh --check` fails if one differs from what its source
compiles to, and a module that is not SPIR-V is `EngineError::ShaderCompile` before a driver
sees it. The kernels use no optional device feature (no 8-, 16- or 64-bit types): weights and
the pool are read as 32-bit words and half floats are converted in integer arithmetic.

Unlike Metal, nothing is shared with the host. Weights are copied to device memory, one buffer
per matrix. The KV pool is device memory; blocks enter and leave through staging buffers by
copies on the transfer queue, each with a fence (`poll_fence` completes a copy that has
finished; eight can be under way). `VulkanKvStore` is the cache's tier-0 store over it, with no
host addresses, so the cache keeps a tier 1 in host memory between it and NVMe. A batch is one
command buffer on the compute queue: embeddings in, kernels, logits back. Queues: compute on a
family that does not draw if there is one; copies on a transfer-only family if there is one
(`TransferQueue::Dedicated`), else another queue (`Separate`), else the compute queue
(`Shared`, with a `tracing::warn!`; a software device is also a warning).

Proof, on two Vulkan implementations: **MoltenVK 1.4.2** on this Mac (`Apple M4 Max`, transfer
queue `Separate`; `VORTEX_VULKAN_LOADER=/opt/homebrew/lib/libvulkan.dylib`) and **Mesa llvmpipe
22.3.6** (Vulkan 1.3.230, software, one queue, `Shared`) in the Linux container image
`vortex-ci-vulkan:1.100.1`. Device tests are `#[ignore]`d and run with `-- --ignored`:

- `cargo test -p engine-backend --lib vulkan` (2 tests, no device needed): the choice of queues
  on the families real devices report, a transfer-only family included; the shipped kernels are
  SPIR-V and five kinds of bytes that are not are refused by name.
- `cargo test -p engine-backend --lib vulkan -- --ignored` (3 tests): device buffers start
  zeroed; a buffer larger than a kernel can address, more kernel calls than a batch was built
  for and more work groups than the device runs are errors; the kernels' half-float
  conversions agree with the host's for all 65,536 halves, every tie and 325,630 floats.
- `cargo test -p engine-backend --test vulkan_parity -- --ignored` (11 tests): the nine
  comparisons of the Metal list above, from the same code (`tests/common/parity.rs`, generic
  over the backend), with stored keys and values read back through the store; plus 24 uploads
  and 24 reads started before any fence is polled, and a store that outlives its backend.
  **Largest logit difference: MoltenVK 6.7e-6 with `f32` keys and values and 5.4e-4 with half
  floats; llvmpipe 6.3e-6 and 5.2e-4.** Through the real cache: blocks went pool, host memory,
  NVMe and back (`moved_to_tier1: 25, promoted_from_tier1: 6, spilled: 7, restored: 17,
  io_errors: 0`).
- `cargo test -p engine-backend --test zero_alloc -- --ignored`: 0 allocations in the Vulkan
  decode loop, debug and release, on MoltenVK and on llvmpipe. It first found one: the standard library's mutex
  on macOS allocates itself at its first lock, which is now taken when the mutex is created.
  The same run is the first zero-allocation coverage of the cache's tier-1 path.
- Real files on MoltenVK (`real_model_parity ... vulkan`, every logit, 13 steps): `f32` keys
  and values 4.6e-5 (Qwen2.5-0.5B) and 1.8e-4 (SmolLM2-1.7B); half floats 7.0e-3 on both; same
  token at every step. Not run on llvmpipe: Qwen's output matrix is 145 MB and that driver
  lets a kernel address 128 MiB, which the backend refuses by name.
- Whole workspace on macOS, this commit's tree: fmt clean, clippy clean, `cargo test
  --workspace` 178 passed, 0 failed, 17 ignored (15 need a Vulkan device, 2 a model file).
  The 15 were then run on MoltenVK and on llvmpipe (2026-12-11, after the last code change):
  all pass on both.

**Mutation check for Phase 3** (`scripts/mutation-check.py 18 19 ... 53`, 2026-12-11, on
4ffc18a plus the script): the code was broken in 36 more ways, one at a time, and the tests run
each time. **All 36 were noticed.** In the CPU reference (15): RoPE turned the other way and
pairing the wrong elements, SwiGLU without its gate, RMSNorm without eps, the NEON dot product
dropping its tail, unscaled attention, every head reading the first key head, values stored
over keys, biases left out, logits taken from the wrong tokens, a NaN logit accepted, half
floats rounding ties up, and the Q4_K, Q8_0 and Q6_K decoders each wrong in one way. In Metal
(5): RoPE, shared key heads, Q4_K's minimum, the place a token is stored, unscaled attention.
In the Vulkan host code (8): a block read from the wrong slot, a finished read not handed
over, a slot copied onto itself, unscaled attention, values stored over keys, a module that is
not SPIR-V passed to the driver, and the two limits (kernel calls per batch, buffer size) not
enforced. In the Vulkan kernels, recompiled to SPIR-V for each run (8): RoPE, shared key
heads, Q4_K's minimum, Q6_K off by one, biases, half-float ties, the place a token is stored,
the residual not added. The CPU mutations are noticed by the CPU backend's own tests (the
oracle in `tests/cpu_reference.rs` and the unit tests), not only by Metal disagreeing with it.
The 17 mutations of Phases 1 and 2 were run again with the reworked script: all 17 noticed.
Afterwards `git status --short` showed nothing but the script, and `build-shaders.sh --check`
passed. The Vulkan mutations need a Vulkan device and the kernel ones Docker; the script says
NOT RUN where either is missing.

**Licences and advisories with the Vulkan crates** (the command of the Phase 2 paragraph,
2026-12-11): licenses ok, bans ok, sources ok. Advisories fail on `paste` alone, as before
(finding 2).

**CI on e8b13a8** (`VORTEX_CI_CACHE=/Volumes/LLMarioBuild/vortex-ci
vortex-engine/scripts/ci-local.sh`, source from `git archive`, Rust 1.100.1, 2026-12-11 00:34
PST; record `<git common dir>/ci-local/vortex-e8b13a8….pass`):

- macOS arm64 PASS: fmt and clippy clean; `cargo test --workspace` 178 passed, 0 failed, 17
  ignored; release zero-allocation 1 passed (CPU and Metal); Vulkan on MoltenVK 14 passed (3
  device tests, 11 parity tests) and the release Vulkan zero-allocation test passed; 0 warning
  lines.
- Linux arm64 (Docker, `vortex-ci-vulkan:1.100.1`) PASS: `build-shaders.sh --check` (14 SPIR-V
  files match their sources); fmt and clippy clean; `cargo test --workspace` 163 passed, 0
  failed, 20 ignored (the Metal tests are macOS only); release zero-allocation 1 passed;
  Vulkan on llvmpipe 14 passed and the release Vulkan zero-allocation test passed; 0 warning
  lines.
- Still ignored on both legs: the two real-model comparisons, which need a model file (run by
  hand, results above), and on Linux the four `io_uring` tests (finding 1).
- 56f5cbe (documents only, the commit that was pushed as the head of Phase 3), 2026-12-11
  00:37 to 00:43 PST: `vortex-engine/scripts/ci-local.sh` PASS on both legs with the same
  counts (macOS 194 passed, 0 failed, 18 ignored; Linux 179 passed, 0 failed, 21 ignored; 0
  warning lines; Vulkan tests run on both), record `vortex-56f5cbe….pass`; the repository's
  `scripts/ci-local.sh` PASS in 3m18s (linux-test 493 passed, macos-test 514 passed and 1
  ignored, linux-engine 4, macos-engine 4, macos-desktop 32 node tests, licences ok; the
  Windows legs cannot be reproduced on a Mac), record `56f5cbe….pass`.

### Phase 4: scheduler, speculation and server (work done; the Linux CI leg is outstanding)

Commands are run in `vortex-engine/` on macOS 27 (Apple M4 Max), Rust 1.92.0, debug build.

**Step 1, groundwork** (2026-12-11):

- `KvCache::rollback(seq)` (`engine-kv/src/cache.rs`): takes back tokens that were appended
  and not committed and frees the blocks only they used; `KvStats::rolled_back` counts them.
  `cargo test -p engine-kv --test rollback`: 5 passed (a rejected draft leaves usage and the
  block table as they were; the accepted part is kept and sealed; a draft on a tail shared
  with a fork; a stale handle; a seeded stress of drafts, forks and spills with the full audit
  after every operation and an empty cache at the end). The zero-allocation loop
  (`tests/zero_alloc.rs`) now drafts 20 tokens and rolls 17 back every seventh step: 0
  allocations.
- `EngineConfig` (`engine-core/src/config.rs`) gained `max_batch_tokens`, `max_batch_rows`,
  `max_context`, `max_running`, `admission_lookahead`, `max_queued` and `speculation`
  (`SpeculationConfig`: `enabled` false by default, `ngram`, `max_draft`,
  `min_acceptance_pct`). `cargo test -p engine-core`: 24 passed.
- **No change to `ExecutionBatch` was needed.** A sequence may have several rows in one batch
  (documented in `engine-proto/src/batch.rs`): `several_decode_rows_of_one_sequence` in the
  shared parity harness feeds seven tokens as seven decode rows of one batch, alone and behind
  the same sequence's prefill row, and compares every logit **bit for bit** with one token per
  batch. It passes on the CPU reference, on Metal and on Vulkan (MoltenVK); llvmpipe runs it
  in CI. Finding 5 (no sequence ids in a batch) is settled the way it was written: the
  scheduler maps rows to sequences.
- `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings`
  clean; `cargo test --workspace`: 184 passed, 0 failed, 18 ignored; Vulkan device tests on
  MoltenVK: 3 + 12 passed.

**Step 2, scheduler core** (2026-12-11; `crates/engine-scheduler`):

- `request.rs`: `GenerationRequest::new(prompt, max_tokens, sampling)` returns the request and
  its `TokenStream` (a lock-free ring sized for the whole output, so the scheduler never waits
  for a reader; dropping the stream cancels the request). `Sampling { temperature, top_p, seed
  }`, `StreamEvent::{Token, Done { reason, usage }}`, `FinishReason`, `Failure`, `Usage`.
- `scheduler.rs`: `Scheduler<T: Tier0Store>` owns the cache and the requests and is stepped by
  `build(&mut Job)` and `complete(&Job)`; `poll()` (NVMe completions and admission) is safe
  while a batch is in flight. A `Job` is the `ExecutionBatch`, one `RowSampling` per decode
  row, the result and an error slot. The module documentation describes a request's life,
  waiting for a shared prefix, and what happens when tier 0 is full.
- How the specification's words were read: **chunked prefill** is at most `max_prefill_chunk`
  prompt tokens of one sequence per batch, the prompt's last token riding with the last chunk
  as a decode row; **NVMe admission lookahead** is `admission_lookahead` requests begun beyond
  the `max_running` that compute, so their restores overlap compute. Added beyond the words: a
  request waits to be begun while a begun sequence is still computing tokens the two share, so
  requests that arrive together compute a common prompt once.
- `cargo test -p engine-scheduler`: 5 unit tests and 18 in `tests/scheduler.rs` pass (about
  45 s, debug). Every request's output is compared with a fresh CPU backend fed the prompt and
  then one token per batch (`tests/rig/mod.rs`, which reuses `engine-backend`'s test kit by
  path); the cache's full audit runs after every batch. Covered: chunk shapes (99 prompt
  tokens as 24+24+24+24+3 with the last token as a decode row); five requests sharing batches;
  a batch of 3 rows shared by 7 sequences; 8 requests arriving together with a 160-token
  system prompt (70 prefix-hit blocks, 0 blocks computed twice, prefill tokens exactly the
  first prompt plus the others' own text); a conversation's next turn; end-of-sequence; a full
  context; refused submissions; sampling settings and repeatable draws on decode rows;
  cancel and dropped streams; preemption with and without an NVMe tier (4 sequences needing
  twice tier 0, outputs still exact); a request too large for tier 0 is failed, not starved;
  blocks restored from NVMe for requests begun ahead; a failed batch fails only its requests;
  misuse of `build`/`complete`; shutdown leaves the cache empty; and a seeded random mix of
  bursts, cancellations and pressure (3 seeds: 17 to 48 preemptions, 41 to 81 restores, 8 or 9
  waits for a prefix each, every output exact, cache empty at the end).
- The first version of that random mix never preempted and waited for a prefix once in three
  seeds; it was retuned (bursts, tier 0 of 16 slots) and now asserts that it reaches each.
- `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and
  `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p engine-scheduler` clean;
  `cargo test --workspace`: 207 passed, 0 failed, 18 ignored.

**Step 3, engine threads and sampler** (2026-12-11; `crates/engine-scheduler`):

- `engine.rs`: `Engine::start(cfg, scheduler, backend) -> EngineHandle`. A control thread
  (`vortex-control`) owns the scheduler and the cache; an execution thread (`vortex-exec`)
  owns the backend and the sampler. One `Job` travels between them through two SPSC rings by
  value; idle threads park and are unparked by whoever gives them work. While a batch is
  computed the control thread takes requests, collects NVMe completions and begins waiting
  sequences. `EngineHandle::{submit, metrics, is_running, backend, shutdown}`; `submit` works
  from any thread (a bounded `crossbeam-channel`, already in the lock file); `shutdown`
  finishes the batch in flight, ends every request with `Failure::Shutdown`, joins both
  threads, empties the cache, audits it and returns a `ShutdownReport` (`is_clean()`).
  Dropping the handle shuts down. The only lock is the metrics snapshot (control thread once
  per batch, and readers); the execution thread never takes it.
- `sampler.rs`: temperature and top-p. The one random number of a choice is
  `Sampling::draw(position)` (splitmix64 of seed and position), so a request's tokens do not
  depend on what shares its batches. The nucleus is found by partial selection (the heaviest
  64, widening by 4 if needed), checked against a full sort.
- `engine-scheduler` now depends on `engine-backend` (for the `ComputeBackend` trait).
- `cargo test -p engine-scheduler`: 12 unit tests, 18 scheduler tests, 7 engine tests
  (`tests/engine.rs`) and the allocation test pass. Engine tests: twelve requests from four
  threads, greedy and sampled, each equal to the reference (the reference samples from its
  own logits with the same draw); a sampled request alone and in company gives the same
  tokens, another seed and greedy give others; a reader woken by its waker instead of polling;
  a full queue refuses and shutdown ends requests that were running, queued, and not yet
  taken; cancelling frees the running slot; a batch the backend refuses fails its requests and
  the engine carries on; a backend that panics stops the engine without hanging and without a
  leaked block. After every shutdown: both threads joined, `audit_empty` clean, cache file
  removed.
- `tests/zero_alloc.rs`: a counting global allocator armed for **every thread of the process**
  (control, execution, the cache's I/O threads, the reader) while 8 requests are submitted,
  read their shared prompt back from NVMe (at least 6 blocks restored), prefill in chunks,
  decode with greedy and sampled rows and end: **0 allocations**, and the outputs equal the
  references. The counter was checked: a `Box` per batch planted on the execution thread gave
  131, a `Vec` per token planted on the control thread gave 460 (both removed again).
- The engine and allocation tests were run 25 times in a row: 0 failures.
- `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p engine-scheduler` clean;
  `cargo test --workspace`: 222 passed, 0 failed, 18 ignored.
- The engine on Metal and Vulkan is covered by step 4's `tests/devices.rs`.

**Step 4, n-gram speculation** (2026-12-11; `crates/engine-scheduler`):

- `scheduler.rs`: with `speculation.enabled`, after the decode and prefill rows are planned,
  each decoding sequence may get a draft from `draft_for` (what followed the most recent
  earlier occurrence of its last `ngram` tokens in its own text; the occurrence with a full
  draft after it, else the one with the most), cut before an end-of-sequence token and to what
  the request and the batch have room for. The draft tokens are further decode rows of the
  same batch, right after the sequence's own decode row. `complete` walks the chain: a draft
  row counts only if it was fed the token the model chose before it; counted rows are
  committed and their tokens delivered, the rest is `KvCache::rollback`ed. A sequence with
  fewer than `min_acceptance_pct` of its last 16 or more draft tokens accepted stops drafting
  for its next 32 tokens. Sampled rows use the draw of their position, so drafts are judged
  against what sampling would have chosen. Off by default.
- New counters: `drafted_tokens`, `accepted_draft_tokens`, `speculation_pauses`.
- `tests/speculation.rs` (7 tests). With a scripted stand-in model whose output the test
  predicts: a right draft delivers 9 tokens per batch (90 tokens in 10 batches, the first
  holding the prompt, its last token and 8 draft rows); a draft right only so far keeps the
  right part and rolls back the rest (`rolled_back == drafted - accepted`); `max_tokens` of
  1, 2, 8, 9, 10, 11, 19, 31, a full context and an end-of-sequence token inside a chain all
  end exactly where they do without drafts; a sequence that drafts badly pauses. With the real
  tiny model: six requests with repeating prompts, sharing batches under cache pressure, each
  equal to the one-token-per-batch reference (192 of 245 draft tokens accepted, 53 rolled
  back, cache empty at the end); and sampled requests through the engine's threads.
- `tests/devices.rs`: the engine with speculation, a shared prompt, greedy and sampled
  requests and an NVMe tier on **CPU, Metal and Vulkan** (MoltenVK here; the Vulkan test is
  ignored by default like the backend's). Each backend's output equals that same backend fed
  one token per batch; blocks were spilled and restored; shutdown clean on all three.
- `tests/zero_alloc.rs` now has speculation on inside the counted stretch (more than 20 draft
  tokens, more than 10 rolled back): still 0 allocations on all threads, three runs.
- The test rig (`tests/rig/mod.rs`) builds on any of the three backends (`RigOpts::backend`).
- `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p engine-scheduler` clean;
  `cargo test --workspace`: 233 passed, 0 failed, 19 ignored;
  `VORTEX_VULKAN_LOADER=/opt/homebrew/lib/libvulkan.dylib cargo test -p engine-scheduler
  --test devices -- --ignored`: 1 passed.
- Not measured: whether speculation makes anything faster. On the CPU backend a draft row
  costs as much as a decode row, so it cannot; on a GPU it depends on how much of a batch's
  cost is per row. `vortex bench` (step 6) can compare.

**Step 5, HTTP server** (2026-12-11; `crates/engine-server`, and `launch` in
`crates/engine-scheduler`):

- New crates, as approved: `axum` 0.8.9 (features `http1`, `http2`, `json`, `tokio`; no
  default features) and `tokio` 1.54.1 (`rt-multi-thread`, `net`, `sync`, `time`, `signal`).
  One more direct dependency, named in the session before it was added: `futures-core`
  (MIT OR Apache-2.0), the home of the `Stream` trait axum's streaming response takes; axum
  already brought it, so it adds no package. `Cargo.lock`: 125 to 160 packages.
  `cargo deny --manifest-path Cargo.toml --config ../deny.toml check advisories licenses bans
  sources` (cargo-deny 0.20.2): licences, bans and sources ok; advisories fail on `paste`
  RUSTSEC-2024-0436 only, which is finding 2 and not new; `hashbrown` is now in the lock in
  two versions (a warning).
- `engine-scheduler/src/launch.rs`: `launch(model, cfg, opts) -> Launched { engine, info }`,
  from a model file to a running engine. `BackendChoice::{Auto, Cpu, Metal, Vulkan}`; `Auto`
  is Metal on macOS and Vulkan elsewhere and falls back to the CPU backend with a
  `tracing::warn!` that says why (invariant 5); a backend asked for by name is an error if it
  cannot be made. KV memory is given in bytes. The cache file is always
  `<kv_dir>/vortex-kv-<process id>-<n>.bin`, never a path the user names, because opening it
  empties it. `tests/launch.rs` (3 run, 1 ignored): CPU with a cache file (a bystander file
  in the directory is untouched, two engines in one directory get a file each, both gone
  after shutdown), Metal by name and by default, and refusals (too little KV memory for one
  sequence, a context the model does not have, a cache file smaller than a block). The
  Vulkan one is ignored by default and passes with the loader set.
- `engine-server/src/template.rs`: `ChatTemplate::{ChatMl, Llama3}`, recognised from the
  markers in the model's own template text (GGUF `tokenizer.chat_template`, or
  `tokenizer_config.json` beside a safetensors file); a model with neither marker, or both,
  is refused unless a template is named. No Jinja. **Difference from a model's own template:
  no default system message is added** (Qwen's adds one when the conversation has none).
- `api.rs`: the request body and its validation. Read: `messages` (system, developer, user,
  assistant; text content, or parts of type text), `max_tokens` / `max_completion_tokens`,
  `temperature` (0 to 2, default 1), `top_p` (default 1), `seed`, `stream`,
  `stream_options.include_usage`, `stop` (up to four). Refused with a 400 that names the
  parameter: tools and functions, `tool_choice` other than none, `n` other than 1,
  `logprobs`, `logit_bias`, a `response_format` other than text, non-zero presence or
  frequency penalty, tool messages, image parts. Unknown fields are ignored. Errors have
  OpenAI's shape.
- `stop.rs`: stop strings over text that arrives in pieces (holds back what could still
  become one). `metrics.rs`: the `/metrics` page, Prometheus text written by hand (engine and
  cache counters, per-tier slots, chat outcomes, a time-to-first-token histogram).
- `lib.rs`: `open(setup, cfg, launch) -> (Arc<AppState>, EngineInfo)` (tokenizer, template,
  the template's end-of-turn tokens added to the end-of-sequence tokens, engine), `router`,
  `run(listener, state, shutdown)`. A reply is driven by the request's waker through a
  `tokio::sync::Notify`; a stream is produced by its own task and sent as server-sent events
  (`chat.completion.chunk`, a final chunk with `finish_reason`, an optional usage chunk,
  `data: [DONE]`); a client that goes away cancels its request; a request without a seed
  gets a fresh one; `max_tokens` is cut to what the context has left; a full queue is a 429;
  a failure after the stream began is an error event and no `[DONE]`. On shutdown the engine
  is stopped first, which ends every reply in flight, then the connections close.
- `cargo test -p engine-server`: 18 unit tests and `tests/http.rs` (9 tests, about 1.3 s),
  over a real loopback socket with a std-only HTTP/1.1 client, a tiny Qwen-shaped GGUF and a
  byte-level `tokenizer.json` with ChatML's special tokens (`tests/support/mod.rs`). Replies,
  greedy and sampled, equal a backend fed one token per batch with nothing in between;
  streamed text equals the reply in one piece; a repeated prompt reports its cached tokens;
  seeds, stop strings (also across a stream) and the model's own end of turn; every refusal
  above; `/v1/models`, `/health`, `/metrics` values; a client hanging up in a stream and
  during a one-piece reply (both cancelled, the server goes on); shutdown with a stream
  running and a request queued (error event without `[DONE]`, a 503, report clean, cache file
  gone, port closed); a full queue (429). Run 9 times in a row: 0 failures.
- `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings`
  clean; `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p engine-scheduler -p engine-server`
  clean; `cargo test --workspace`: 263 passed, 0 failed, 20 ignored;
  `VORTEX_VULKAN_LOADER=/opt/homebrew/lib/libvulkan.dylib cargo test -p engine-scheduler
  --test launch --test devices -- --ignored`: 2 passed.
- Not yet checked: cleartext HTTP/2 (the feature is on; step 6 checks it with
  `curl --http2-prior-knowledge` against the real model), and anything on Linux.

**Step 6, command line** (2026-12-11; `crates/engine-cli`):

- `vortex serve --model <FILE> [options]` and `vortex bench --model <FILE> [options]`
  (`vortex help serve`, `vortex help bench` list them). `args.rs`: the parser, by hand
  (`--name value`, `--name=value`, flags; an unknown, repeated or valueless option is an
  error, exit status 2). `setup.rs`: the options both commands share (`--tokenizer`,
  `--chat-template`, `--backend`, `--config` for an `EngineConfig` JSON file, `--context`,
  `--parallel`, `--kv-memory-mb`, `--kv-host-mb`, `--kv-dir`, `--kv-file-mb`, `--kv-dtype`,
  `--kv-io` (added with the first Linux run, below), `--no-direct-io`, `--speculate`, `--log-level`). `log.rs`: a `tracing` subscriber of about
  60 lines that writes one line per event to standard error, so warnings are seen (no
  `tracing-subscriber` crate). No new crate in this step; `engine-scheduler` re-exports
  `KvDtype`.
- `serve.rs`: `--host` (default 127.0.0.1; any other address logs a warning that there is no
  TLS and no authentication), `--port` (default 8080; 0 takes a free one), `--model-id`.
  Prints `listening on http://<address>` on standard output. Ctrl-C or SIGTERM stops the
  engine, which ends the replies in flight; connections get 10 s to close; exit status 0
  only if the engine's shutdown report is clean.
- `bench.rs`: requests in this process, no HTTP: `--requests`, `--concurrency`,
  `--max-tokens`, a shared system prompt (`--system-tokens N` generates one, `--system-file`
  reads one), `--temperature`, `--seed`, `--json`, `--show-output`. After one warm-up
  request it reports tokens per second, time to first token, the share of prompt tokens
  served from the cache, batches, draft tokens, cache counters and a digest of all output
  tokens (to compare two runs).
- `cargo test -p engine-cli`: 12 unit tests and `tests/cli.rs` (4 tests, about 16 s) that run
  the built binary on the tiny model of the server's tests: help, version and mistakes
  (status 2, nothing on standard output); `bench` (five of six requests take the shared
  prompt from the cache, the digest is the same on a second run and with `--speculate`,
  another with a sampling seed, the cache file is gone); `serve` (answers on a port it
  picked, a stream equals the reply in one piece, SIGTERM during a running stream gives exit
  status 0, "stopped cleanly", the stream cut without `[DONE]`, the cache file gone, the port
  closed); refusals (a port that is taken, a context the model does not have, a host name
  instead of an address, an unknown template).
- `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` clean;
  `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p engine-scheduler -p engine-server
  -p engine-cli` clean; `cargo test --workspace`: 279 passed, 0 failed, 20 ignored.
- **Real model** (release build; Qwen2.5-0.5B-Instruct Q4_K_M GGUF,
  `/Volumes/ARGUS5/AIPROJECTS/vortex-models/qwen2.5-0.5b-instruct-q4_k_m.gguf`, with the
  model's `tokenizer.json`, downloaded 2026-12-11 07:52 PST to
  `/Volumes/ARGUS5/AIPROJECTS/vortex-models/qwen2.5-0.5b-instruct-tokenizer/`, see the ops
  log). **The Mac was not idle** (another application at about 70 % of a core, a virtual
  machine, 12 of 13 GB of swap in use), so the times below show that it works, not how fast
  it is.
  - `vortex bench --backend metal --context 8192 --requests 8 --concurrency 8 --max-tokens
    160 --system-tokens 4000`: 8 requests of about 4,036 prompt tokens, 4,003 of them the
    shared system prompt. 28,000 of 32,287 prompt tokens came from the cache (86.7 %: seven
    requests reused 4,000 tokens each, 1,750 blocks), 4,279 were computed, 7 requests waited
    for the shared prefix. 220 tokens generated in 6.44 s, first token after 4.88 s (the one
    prefill of the system prompt, about 820 tokens/s), all eight replies ended by the model,
    shutdown clean. The replies are sensible: each restates a rule from the system prompt.
  - Speculation, same run with `--speculate`: the same output digest, 31 batches instead of
    38, 196 tokens drafted and 58 accepted, 6.29 s instead of 6.44 s. Not a measured
    speed-up: the difference is within what a busy machine does. On the CPU backend the
    same: equal digests with and without, 153.9 s against 148.2 s.
  - The same workload on `--backend cpu`: 148 s (first token after 135 s). See finding 19.
  - CPU with half-float, CPU with `f32` and Metal with `f32` keys and values give the same
    220 tokens. Metal with half floats (the default) gives the same for seven replies and
    another word from the eleventh token of one reply, where two rules of the generated
    prompt fit the question equally. Recorded under finding 10.
  - `vortex serve --backend metal --port 0 --kv-dir <scratch> --kv-file-mb 256`, my own
    process on a loopback port the system picked, about one minute: `/health` over HTTP/1.1;
    `/v1/models` and a streamed chat over cleartext HTTP/2 (`curl --http2-prior-knowledge`
    reports HTTP version 2; the stream ends with a usage chunk and `[DONE]`); "What is the
    capital of France?" answered "The capital of France is Paris." with `finish_reason` stop;
    a `stop` string cut "1, 2, 3, 4, " before the 5; a request with `tools` got the 400; a
    repeated system prompt showed 16 cached tokens; `/metrics` agreed; SIGTERM gave exit
    status 0 and "stopped cleanly", and the cache file was gone.
- Known small differences from OpenAI's API, by design or left as they are: a reply ended by a
  `stop` string reports the completion tokens the engine computed, which can be one or two
  more than the text shows, and the engine's own counters call that request cancelled; no
  default system message is added; the `model` field of a request is not checked, since one
  model is loaded.

**Step 7, the Gate 4 test** (2026-12-11; `crates/engine-server/tests/gate4.rs`):

- The test: a server on a real loopback socket (tiny Qwen-shaped model, a tokenizer that
  makes one token of every byte, context 4,608, prefill chunk 512 as in the specification,
  512 blocks of KV memory and 512 of cache file, where eight private copies of the prompt
  would need 2,056). Eight client threads, released together by a barrier, each send a
  streaming request with the same system prompt of **4,129 tokens** and a question of their
  own; four are greedy and four sampled with their own seed. Checked:
  - every stream ends with `[DONE]`, and its text, finish reason and usage are those of the
    same request computed alone by a fresh backend of the same kind (the whole prompt as one
    batch, then one token per batch, no cache);
  - the eight overlapped in time, and the replies are not all one text;
  - prefix-cache hits: one request reports 0 cached prompt tokens and the other seven report
    4,144 each (259 blocks: the prompt and the template's opening); 1,813 blocks were found
    cached (7 x 259); 4,583 of the 33,599 prompt tokens were computed, in 33 batches; no
    sequence was preempted; `/metrics` shows the same numbers;
  - clean shutdown: the report is clean (no fault, no leak, no I/O error, the execution
    thread joined; the control thread is joined by the call that returns the report), no
    sequence, block or slot is in use, nothing is pending, the cache file is gone and the
    port refuses connections.
- `cargo test -p engine-server --test gate4`: 2 passed (CPU 3.7 s, Metal 0.9 s), 1 ignored;
  with `VORTEX_VULKAN_LOADER=/opt/homebrew/lib/libvulkan.dylib ... -- --ignored`: the Vulkan
  one passes (MoltenVK, 15 s). The numbers above are the same on all three backends.
- **What the test found.** One of the eight replies ended inside a multi-byte character, and
  the server never sent the bytes the stream decoder was holding back. Fixed:
  `StreamDecoder::finish` (`engine-core/src/tokenizer.rs`) returns what is held at the end
  of a sequence, as U+FFFD like one-shot decoding, and the server sends it (through the stop
  matcher). A unit test cuts an emoji after 1, 2 and 3 of its 4 bytes.
- **The compute backend is optimized in debug builds**: `[profile.dev.package.engine-backend]
  opt-level = 2` in `Cargo.toml` (debug assertions and overflow checks stay on). Measured
  first: unoptimized, the CPU variant of the gate test took 145 s, nearly all of it the
  backend computing 4,000-token prompts; optimized it takes 3.7 s, and `cargo test
  --workspace` takes 41 s. Finding 20 has what this changes for the older tests.
- **Tests that had passed for the wrong reason.** With the backend fast, a reply of 400
  tokens is over in about 40 ms, and four tests that needed a request to be still running
  (a client hanging up, shutdown with replies in flight, a full queue, SIGTERM in the CLI
  test) had only caught one in flight because the debug build was slow; one of them began to
  fail. They now use a greedy reply of 4,500 tokens in a 4,608-token context, which runs for
  about a second (`ServerOpts::long_context`, `LONG_REPLY`), and assert that nothing had
  completed when they acted.
- New test `a_client_that_leaves_while_its_request_waits_is_noticed`: a stream whose request
  is still queued notices its client has gone at its next check (250 ms) and the request is
  cancelled without ever being computed.
- `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` clean;
  `cargo test --workspace`: 283 passed, 0 failed, 21 ignored; the Vulkan-only tests of
  `engine-backend`, `engine-scheduler` and `engine-server` and the release-build allocation
  tests of `engine-backend` and `engine-scheduler` pass.

- **Mutation check, Phase 4** (`scripts/mutation-check.py 54 ... 87`, 34 mutations of the
  rollback, the scheduler, speculation, the sampler, the launcher, the server and the command
  line): **34 caught, 0 not caught.** Along the way:
  - "the execution thread drops a batch's error" was not noticed by any test, and need not
    be: the result of a failed batch does not answer the batch, and the scheduler checks that
    as well, so the requests fail either way. The mutation in the list is now the
    scheduler's side ("a batch that failed is treated as computed"), which two tests catch.
  - "serve listens on every interface by default" made the test run hang, and the script's
    time limit stopped `cargo` but not the server the test had started; it stayed up on all
    interfaces for about 16 minutes until I stopped it (ops log, 2026-12-11 08:27). The
    script now stops a hung run with everything it started and reports it as HUNG, and the
    command-line tests give a `vortex` that should refuse 20 s to end. Rerun: caught by two
    tests.
  - The mutation that makes a waiting stream ignore a vanished client was the reason for the
    new test above.

- **The older mutations again** (`scripts/mutation-check.py 1 ... 53`, 2026-12-11 08:48 to
  08:56 PST, because debug builds now optimize the backend): **45 caught, 0 not caught, 8 not
  run.** The eight are the Vulkan kernel mutations (46 to 53): they recompile a shader with
  the GLSL compiler in the Docker image, and Docker was not running. They were all caught on
  2026-12-11 00:15 (before the profile change); rerun them when Docker is up:
  `scripts/mutation-check.py 46 47 48 49 50 51 52 53`.
- **CI on e345c64** (2026-12-11 08:46 to 08:48 PST):
  - `vortex-engine/scripts/ci-local.sh`: **did not run** ("Docker is not running"; the script
    reads its Rust version from the Docker image before either leg). No pass record exists
    for e345c64.
  - The macOS leg by hand: `git archive e345c64 vortex-engine` into an empty directory, the
    script's environment (`RUSTUP_TOOLCHAIN=1.100.1`, `--locked`, `CARGO_INCREMENTAL=0`, the
    target directory `/Volumes/LLMarioBuild/vortex-ci/target-macos`, MoltenVK through
    Homebrew's loader), its five steps and four Vulkan steps in order: **all nine pass**;
    `cargo test --workspace --locked` 283 passed, 0 failed, 21 ignored; the release-build
    allocation tests 1 + 1 passed; the Vulkan steps 15, 1, 2 and 1 passed (the last is the
    Gate 4 test on Vulkan); 0 warning lines. This is evidence, not a recorded pass.
  - The Linux leg and the repository's `scripts/ci-local.sh`: **not run** (both need Docker).

**Phase 4's first run on Linux, and what it found** (2026-12-11 from 09:58 PST; owner: "Yes,
start Docker"; Docker Desktop turned out to be running again already):

- `vortex-engine/scripts/ci-local.sh e345c64`: macOS **PASS** (304 passed, 0 failed, 22
  ignored, 0 warning lines, Vulkan tests run); Linux **FAIL** (4 tests). Three causes, all
  fixed in the commit after e345c64:
  1. **The launcher could only use the platform's own cache-file I/O**, which on Linux is
     `io_uring`, and Docker's seccomp profile forbids it (finding 1). `launch` refused to
     start, loudly and correctly, but there was no way to choose the thread pool: every test
     that launches an engine with a cache file failed in the container, and so would
     `vortex serve --kv-dir` in any such container. Now `LaunchOptions::io_engine`
     (`IoEngineKind`, default `Platform`) and `--kv-io platform|io-uring|threads`. Nothing
     falls back by itself; the tests choose the thread pool. New test: on macOS `io-uring`
     is an explicit error and leaves no cache file.
  2. **On Mesa 22.3's software driver the Vulkan backend computed long contexts wrongly, with
     no error** (finding 21). The Gate 4 test on Vulkan showed it: tokens that were neither
     the CPU's nor MoltenVK's. Narrowed with a throwaway test: right up to a context of 1,235
     tokens, wrong from 1,236, alone and through the server alike, at every try. The cause is
     the driver, not the kernel's arithmetic: llvmpipe ends every loop of a shader invocation
     once the invocation has made 65,535 loop rounds in all, and the kernel carries on with
     what it has. The attention kernel makes `context * (3 * (head_dim + 1) + 2) + 2 *
     (head_dim + 1) + 2` rounds for a token, which with the test model's heads of 16 passes
     65,535 between 1,235 and 1,236: exactly where it went wrong. MoltenVK has no such limit.
     Now: when a Vulkan backend starts it runs `shaders/vulkan/loop_selftest.comp` (one loop
     of 4,194,304 rounds, reporting how many ran). If the driver cut it short, the backend
     logs a warning, works out the longest context whose attention fits, and **refuses any
     batch beyond it with an error**; `launch` refuses a configuration whose context is longer
     (and `--backend auto` then takes the CPU, with the usual warning); a model whose rows are
     too wide for the other kernels' loops is refused when the backend is created. Tests:
     the arithmetic (everywhere); on a device, "a long context is right or refused" (on
     llvmpipe: 1,235 tokens within 3.0e-6 of the CPU reference, 1,236 refused; on MoltenVK:
     1,400 tokens within 2.3e-5) and the refusal at launch.
  3. **`vortex-engine/scripts/ci-local.sh` went on after a failed step.** A leg is called from an `if`,
     where `set -e` does nothing, so after the failed step the rest ran and the leg's result
     was the last step's. Here the last step failed too, so the leg was (rightly) FAIL, but a
     failed `clippy` followed by passing tests would have been recorded as a pass. Fixed:
     every step and set-up command ends the leg on failure, and a leg whose log has a failed
     test result is FAIL whatever its exit status. **The earlier pass records were checked
     again**: none of the logs of the eight recorded runs has an `error` line, a failed test
     result or a formatting difference, so they stand.
- **Gate 4 on Vulkan** is therefore proven on MoltenVK only. On Mesa 22.3's llvmpipe it cannot
  run (4,200 tokens of context; that driver computes 1,235 with the test model), and the
  engine says so at launch. The CI script runs that one test on the Mac only and says so in
  the Linux log.

- **Mutation check after these fixes** (2026-12-11 10:17 to 10:19 PST): the eight Vulkan
  kernel mutations that had waited for Docker (46 to 53) and four new ones (88 "the chosen
  cache-file I/O is ignored", 89 "`--kv-io threads` is taken for the platform's way", 90 "the
  context limit forgets the round that ends each loop", 91 "a batch beyond the loop limit is
  computed"): **12 caught, 0 not caught.** With the earlier runs, all 91 mutations in the
  script have been caught on the current code or on code that differs only in these fixes.
  Not covered by a mutation on the Mac: that the loop self-test's answer is used at all
  (MoltenVK has no limit); the Linux leg's two device tests cover it.
- **CI on ea3cbf0** (2026-12-11 10:21 to 10:23 PST, `VORTEX_CI_CACHE=/Volumes/LLMarioBuild/vortex-ci
  vortex-engine/scripts/ci-local.sh`, clean checkout, Rust 1.100.1): **PASS.** macOS: 310
  passed, 0 failed, 25 ignored (49 suites), 0 warning lines, Vulkan tests run (MoltenVK),
  Gate 4 on Vulkan among them. Linux (arm64, Mesa 22.3.6 llvmpipe): 291 passed, 0 failed, 28
  ignored (48 suites), 0 warning lines, Vulkan tests run, Gate 4 on Vulkan not run there.
  Record: `<git common dir>/ci-local/vortex-ea3cbf0e205c94231ff8cd5c9cab2992be47cdfe.pass`.
  The four `io_uring` tests are still ignored in the Linux leg (finding 1).
- **The repository's CI on ea3cbf0** (2026-12-11 10:23 to 10:26 PST, `LLMARIO_CI_NO_PULL=1
  scripts/ci-local.sh`, run 20261211182319-92305, clean checkout; the pull of a newer Rust
  image was switched off so that nothing was downloaded): **PASS**, all six jobs (linux-test
  493 passed, macos-test 514 passed and 1 ignored, linux-engine 4, macos-engine 4,
  macos-desktop 32 node tests, licenses ok; 0 failed). It does not build this workspace
  (finding 3). Record: `<git common dir>/ci-local/ea3cbf0e205c94231ff8cd5c9cab2992be47cdfe.pass`.
- cargo-deny on this workspace's lock file (unchanged since step 5: 160 packages; run again
  2026-12-11 08:45): licences, bans and sources ok; advisories fail on RUSTSEC-2024-0436
  alone (`paste`, finding 2).

## After Phase 4: speed (owner, 2026-12-11: "start item 1 and then item 2, starting with the llama.cpp benchmark")

Item 1 was the two gate verdicts (see "Where it stopped"). Item 2 is making the engine fast.
What exists so far is a measurement and a profile; **no kernel or engine code has been
changed for speed.**

### The benchmark against llama.cpp (2026-12-11 11:05 to 11:25 PST)

`scripts/bench-llamacpp.py` (new; its header says what it does). Both engines are driven over
HTTP on loopback, `/v1/chat/completions`, streamed, temperature 0; the script starts and stops
each server, and the engines take turns. Model Qwen2.5-0.5B-Instruct Q4_K_M (24 layers, hidden
896, 14 heads; its matrices are Q5_0, Q4_K, Q6_K and Q8_0). llama.cpp 0.5.0 (build 11146,
Homebrew), as shipped: `-np 8 -c 36096` (it rounds to 4,608 tokens per slot), `-ngl 99` or
`-ngl 0`. vortex: release build of f3fd0d0's code, `--context 4512 --parallel 8
--kv-memory-mb 432` (432 MiB is what llama.cpp's 36,864 tokens of half-float keys and values
take, so the two hold the same amount). System prompt 4,004 tokens, 128 tokens asked for.

Machine (Apple M4 Max, 12 + 4 cores, 64 GB), checked at 11:03 before the runs: compute scaled
11.1x over 12 processes; memory pressure level 1 (normal), 55 % free; swap 4.7 of 6.1 GB used;
on mains power. Chrome, a Multipass VM and Docker Desktop were running, each under 10 % of a
core. llama.cpp's own log agrees with the client's timing (single request, GPU: 10,644 prompt
tokens/s and 276.7 decode tokens/s in its log; 10,544 and 276.8 at the client).

GPU (vortex on Metal, llama.cpp on Metal; medians of 3 alternating runs):

| Workload | Measure | vortex | llama.cpp | llama.cpp is |
| :--- | :--- | ---: | ---: | ---: |
| single (new 4,004-token prompt) | prompt tokens/s | 863 | 10,544 | 12.2x faster |
| | decode tokens/s at that context | 19.4 | 296.5 | 15.3x |
| shared (8 at once, one new system prompt) | wall time | 12.21 s | 4.34 s | 2.8x |
| | first token, median / last | 5.20 / 5.20 s | 1.82 / 3.29 s | |
| | prompt tokens from cache | 28,000 of 32,352 | 12 | |
| shared-again (prompt already cached) | wall time | 7.55 s | 1.29 s | 5.8x |
| | first token, median | 0.63 s | 0.07 s | |
| | generated tokens/s, all 8 | 120.7 | 752.9 | 6.2x |
| short (8 at once, 38-token prompts) | generated tokens/s, all 8 | 197 | 432 | 2.2x |
| memory (`/usr/bin/footprint`, after the workloads) | | 871 MiB | 1,499 MiB | 1.7x larger |

CPU (vortex's reference backend, which runs on one thread; llama.cpp with `-ngl 0` on its 12
threads; 2 alternating runs, both values given):

| Workload | Measure | vortex | llama.cpp | llama.cpp is |
| :--- | :--- | ---: | ---: | ---: |
| single | prompt tokens/s | 31.3, 32.1 | 445, 486 | about 15x faster |
| | decode tokens/s at that context | 7.8, 7.9 | 123, 193 | 16x to 24x |
| shared | wall time | 202, 200 s | 84, 78 s | 2.5x |
| | first token, median / last | 142 / 142 s | 45 / 80 s, 42 / 73 s | |
| shared-again | wall time | 70, 73 s | 5.1, 4.8 s | about 14x |
| short | generated tokens/s, all 8 | 15.4, 11.9 | 328, 288 | about 20x |
| memory (`/usr/bin/footprint`; mapped weights not counted) | | 549 MiB | 1,587, 1,583 MiB | 2.9x larger |

All 14 server runs (GPU and CPU) ended with exit status 0 on SIGTERM. A release build of the
profiling variant ran on four cores for 34 seconds during the first CPU run of vortex (11:09);
its two CPU runs agree within 3 %.

What the numbers say:

- **The prefix cache does its job and it is not enough.** In `shared`, vortex computed the
  system prompt once and llama.cpp eight times, and llama.cpp still finished in a third of
  the time, because it computes a token about twelve times faster.
- **Memory is the one measure vortex wins**, at equal cache capacity. But vortex's default
  cache is 1,024 MiB whatever the context: in a first try with a 613-token prompt (one run,
  per-request context 1,016, defaults) vortex's footprint was 1,451 MiB against llama.cpp's
  485 MiB. The default should follow `--context` x `--parallel`.
- In `short` and `shared-again` the two engines did not generate the same number of tokens
  (396 against 521; 911 against 912), though both take the likeliest token. Not looked into;
  llama.cpp's GPU path with several tokens in a graph rounds the weights to half floats (see
  `scripts/compare-llamacpp.py`), which can move a close call. The rates are per token.

### Where vortex's time goes on Metal (profile, 2026-12-11 11:10)

Taken with a temporary patch to `crates/engine-backend/src/metal/gpu.rs` (an environment
variable that prints each pass's GPU and wall time, and at a second level runs every kernel
call in a command buffer of its own and prints its GPU time); the patch was undone with `git
checkout` and never committed. One request, 4,003-token system prompt, `vortex bench`.

- **The engine around the kernels costs under 1 %.** A decode pass at a 4,040-token context:
  61.2 ms on the GPU, 61.6 ms in all, 0.03 ms to encode. The scheduler, the ring, sampling
  and the server are not what is slow.
- **Decode, one token, context 4,040**: attention 41.6 ms, the matrix kernel 8.1 ms,
  everything else 1.2 ms. At a context of a few tokens: attention 0.5 ms, matrix kernel
  8.0 ms, the rest 1.2 ms. (llama.cpp's whole token: 3.4 ms at 4,040, 2.8 ms at 600.)
- **Prefill, 512 tokens a pass**: the matrix kernel 294 ms whatever the context; attention
  32 ms for the first pass (context 0 to 512) rising by about 73 ms a pass to 479 ms (context
  3,072 to 3,584); the rest 5 ms. The matrix kernel alone caps prefill at 1,740 tokens/s.
- Attention costs about 45 times more per token in a one-token pass than in a 512-token pass
  at the same context: a one-token pass keeps only 448 GPU threads busy.

Read from the kernels, as likely causes, **not yet tested one by one**:

- `paged_attention_v1`: one SIMD group (32 threads) per head and token, however long the
  context; two passes over the keys; a private array of 256 floats per thread; a divide and a
  remainder per position; the half-float or float choice made inside the inner loops.
- `fused_dequant_gemv`: one thread per output element; a prefill pass decodes each weight row
  again for every one of its 512 tokens; a one-token call on a 4,864-column row is 896 threads
  each walking the row alone (170 microseconds a call against 50 for the wider matrices).

### The plan for speed (owner, 2026-12-11: "Speed work first", asked whether to do it before Qwen4 support)

Metal first, because it is the backend that can be measured here; each step keeps the Gate 3
parity tests green, gets its mutations, and ends with the benchmark above run again.

1. **Done in a first form (9af1007, changed again in 3e901a8, see below).** Attention
   kernel: each key read once, a token's context spread over several thread groups with a
   small combining step. Left for later: a kernel that computes several query tokens against
   a block of keys at once (prefill attention is 10 ms rising to 118 ms a pass, now the
   larger part of a prefill pass at long contexts).
2. **Done (3e901a8, see below).** Matrix kernel for prefill: decode a block of weights once
   and apply it to a tile of tokens. 288 ms a pass became 69 ms.
3. **Done in a first form (3e901a8).** Matrix kernel for decode: a few rows shared out
   across a SIMD group. 7.8 ms a token became 6.6 ms; decoding the weights is now most of
   it (see "what is left" below).
4. **Done (2ace16f, see below).** Default cache size from `--context` x `--parallel` (memory).
5. The same three kernels in Vulkan's GLSL (which also shortens the loops that finding 21 is
   about), parity run on MoltenVK and llvmpipe.
6. CPU reference backend on several threads, still the numerical reference.

### Step 1: the Metal attention kernel in segments (2026-12-11, commit 9af1007, local)

`shaders/metal/paged_attention.metal` now holds `paged_attention_v2` and
`paged_attention_combine` (its header describes the arithmetic); `metal/mod.rs` has the cut
(`Segments::for_batch`), the partial-results buffer (two segments for every token of the
largest batch: 4.3 MiB for this model at the default batch) and the second kernel call;
`metal/gpu.rs` the kernel list. Vulkan and the CPU reference are untouched.

Checked on 9af1007's code (macOS, working tree):

- `cargo fmt --all -- --check` clean; `cargo clippy --workspace --all-targets -- -D warnings`
  clean; `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p engine-backend` clean.
- `cargo test --workspace`: **289 passed, 0 failed, 24 ignored** (286 before; the three new
  ones are the long-context parity test and two unit tests of the cut).
- New `long_contexts_are_attended_in_segments` (`tests/metal_parity.rs`): 602-token prompts in
  one batch, one-token decode steps, rows of long and short context in one batch, heads of 16
  and 64 dimensions, both pool types and block sizes. Largest logit difference 3.7e-5.
- Real model (`VORTEX_TEST_MODEL=...qwen2.5-0.5b-instruct-q4_k_m.gguf cargo test --release
  -p engine-backend --test real_model_parity -- --ignored --nocapture metal`): `f32` keys and
  values 4.15e-5 (4.4e-5 before), half floats 5.86e-3 (5.5e-3 before; finding 10), same token
  at 13 of 13 steps.
- `cargo test --release -p engine-scheduler --locked --test zero_alloc`: 1 passed.
- Mutations (`scripts/mutation-check.py 33 34 35 36 37 92 93 94 95 96 97`): **11 caught, 0
  not caught**; sources restored. Six are new (92 to 97); 97 is caught by the unit tests only
  (the kernel itself does not need a segment to be whole blocks).
- `vortex bench`, one request with a 4,003-token system prompt: the same output digest as
  before the change (`8c6a66770947a7cb`).
- **Not run:** either CI script (they run before a push), the Linux leg, the Vulkan tests
  (no Vulkan or shared code changed).

Benchmark again (11:50 to 11:52 PST, same command, GPU only, medians of 3 alternating runs;
compute scaled 10.6x over 12 processes just before, memory pressure normal):

| Workload | Measure | vortex before | vortex now | llama.cpp now |
| :--- | :--- | ---: | ---: | ---: |
| single | prompt tokens/s | 863 | 1,231 | 10,854 |
| | decode tokens/s at that context | 19.4 | 90.8 | 331.2 |
| shared | wall time | 12.21 s | 5.95 s | 4.35 s |
| | first token, median / last | 5.20 / 5.20 s | 3.56 / 3.56 s | 1.81 / 3.27 s |
| shared-again | wall time | 7.55 s | 2.68 s | 1.41 s |
| | generated tokens/s, all 8 | 120.7 | 345.7 | 687.7 |
| short | generated tokens/s, all 8 | 197 | 196 | 422 |
| memory | | 871 MiB | 769 MiB | 1,496 MiB |

The footprint fell by 100 MiB; why was not looked into (the old kernel kept 256 floats of
private memory for every thread, which is a guess, not a finding).

Profile again (the temporary patch, applied by a script for the build and restored straight
after; never committed): attention is 2.4 ms of a decode pass at a 4,040-token context (41.6
before) and 13 ms rising to 193 ms of a 512-token prefill pass (32 rising to 479). **The
matrix kernel is now the larger part of both**: 288 ms of every prefill pass and 7.8 ms of
every decode pass. Rounds of 64, 128 and 256 positions and one, two or four segments a
token were tried: prefill attention moved by under 20 %, decode attention was best at 64.

### Steps 2 and 3: the Metal matrix kernels (2026-12-11, commit 3e901a8, local)

What changed, all in `engine-backend`'s Metal backend and `shaders/metal`:

- `dequant.metal` (new): the weight decoders, sixteen weights at a time, and **the one order
  of summation** both matrix kernels keep to: a row is cut into spans of 32 columns; a span's
  sum takes its columns in order with fused multiply-adds; the spans are added in order, the
  bias last.
- `fused_dequant_gemm.metal` (new), for batches of more than 8 tokens: a threadgroup of 128
  threads computes a tile of 64 rows by 32 tokens a span at a time; the tile's weights are
  decoded once into threadgroup memory, and each thread adds the span to its own 4 rows by 4
  tokens.
- `fused_dequant_gemv.metal` (rewritten), for up to 8 tokens: one SIMD group computes a few
  rows (4 spans a thread, about), decoding each span once for all its tokens.
- `paged_attention.metal`: **the segments are now 64 positions whatever else is in the
  batch** (in 9af1007 the cut depended on how many tokens the batch had). A batch whose
  segments do not all fit the partial-results buffer (8 segments for every token of the
  largest batch, and never fewer than one token's at the longest context: 17 MiB for this
  model) is computed some tokens at a time. The second kernel always runs.
- `metal/mod.rs`, `metal/gpu.rs`: the choice of kernel, the tile dispatch, the per-call loop.

**Why one order of summation.** `several_decode_rows_of_one_sequence` (Phase 3) requires a
token's logits to be the same, bit for bit, whatever else is in its batch. With a tile kernel
for large batches and another kernel for small ones, that holds only if both add in the same
order. The first tile kernel written here used Metal's SIMD-group matrices
(`simdgroup_multiply_accumulate`), whose order of summation is not documented: it passed the
test only when it was used for every batch size, and at one token it took 16.8 ms a pass
against the old kernel's 7.8 ms. The kernels committed spell the order out instead. This is
finding 23: the spelt-out tile kernel is slower than the SIMD-group one.

Checked on 3e901a8's code (macOS, working tree, before the commit):

- `cargo fmt --all -- --check` clean; `cargo clippy --workspace --all-targets -- -D warnings`
  clean; `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p engine-backend` clean.
- `cargo test --workspace`: **290 passed, 0 failed, 24 ignored** (41 suites).
- `cargo test -p engine-backend --test metal_parity`: 12 passed. Among them the bit-for-bit
  test above (a one-token batch, which the small kernel computes, against the same token in
  a batch of 27, which the tile kernel computes) and every weight format against the CPU
  reference. `long_contexts_are_attended_in_segments` now also runs with room for 608
  tokens a batch, where a 602-token batch needs two attention calls a layer.
- Real model (the command under step 1): `f32` keys and values 2.55e-5 (4.15e-5 after step
  1), half floats 5.48e-3 (finding 10), same token at 13 of 13 steps.
- `cargo test --release -p engine-scheduler --locked --test zero_alloc`: 1 passed.
- Mutations (`scripts/mutation-check.py 33 34 35 36 37 92 93 94 95 96 97 98 99 100 101 102
  103 104`): **18 caught, 0 not caught**; sources restored. 35, 37 and 92 to 97 were
  rewritten for the new code and 98 to 104 are new (104 in all). 96 (an attention call that
  starts at the wrong token) was **not caught at first**: no test had a batch that needed two
  calls; the 608-token case above was added for it. 104 (the small kernel adds a span
  backwards) is caught by the bit-for-bit test alone.
- `vortex bench`, one request with a 4,003-token system prompt: the same output digest as
  before both steps (`8c6a66770947a7cb`), 1.44 s (3.54 s after step 1, 6.07 s before).
- **Not run:** either CI script (they run before a push), the Linux leg, the Vulkan tests
  (no Vulkan or shared code changed).

Benchmark again (12:32 to 12:33 PST, same command, GPU only, medians of 3 alternating runs;
compute scaled 10.7x over 12 processes just before, memory pressure normal; all six servers
exited 0):

| Workload | Measure | vortex at the start | after step 1 | now | llama.cpp now |
| :--- | :--- | ---: | ---: | ---: | ---: |
| single | prompt tokens/s | 863 | 1,231 | 3,358 | 10,258 |
| | decode tokens/s at that context | 19.4 | 90.8 | 102.7 | 313.3 |
| shared | wall time | 12.21 s | 5.95 s | **4.13 s** | 4.19 s |
| | first token, median / last | 5.20 / 5.20 s | 3.56 / 3.56 s | 1.31 / 1.31 s | 1.74 / 3.10 s |
| shared-again | wall time | 7.55 s | 2.68 s | 2.75 s | 1.19 s |
| | generated tokens/s, all 8 | 120.7 | 345.7 | 331.3 | 803.8 |
| short | generated tokens/s, all 8 | 197 | 196 | 212 | 408 |
| memory | | 871 MiB | 769 MiB | 785 MiB | 1,486 MiB |

Eight requests sharing a new 4,004-token prompt now finish as fast as on llama.cpp, with
every first token at 1.3 s. Where all eight decode together over a cached prompt
(shared-again) nothing was gained: the small kernel is no faster than the old one at eight
rows a batch.

Profile (same temporary patch as before; never committed), one request:

| | at the start | after step 1 | now |
| :--- | ---: | ---: | ---: |
| prefill pass of 512 tokens: matrices | 294 ms | 288 ms | 69 ms |
| prefill pass: attention, first to last pass | 32 to 479 ms | 13 to 193 ms | 10 to 118 ms |
| decode pass at 4,040 context: matrices | 8.1 ms | 7.8 ms | 6.6 ms |
| decode pass: attention | 41.6 ms | 2.4 ms | 1.8 ms |
| decode pass: everything else | 1.2 ms | 1.2 ms | 1.2 ms |

Eight decode rows a pass (eight requests at once): matrices 15.9 ms, attention 4.0 ms, other
1.2 ms.

What was tried and measured on the way (each a profile of the same request):

- Tile kernel on SIMD-group matrices: 45 ms a prefill pass, 16.8 ms a one-token pass.
- Spelt-out tile kernel, each thread 4 rows by 4 tokens, weights read one float at a time
  from threadgroup memory: 91 ms; four floats at a time: 69 ms (committed).
- Each thread 8 rows by 4 tokens (tile of 64 by 64): 127 ms with the rows one after another,
  79 ms with them interleaved.
- Multiply and add in place of fused multiply-add: 69 ms, and the same bits.
- With the weight decoding made trivial: 62 ms, so about 7 ms of the 69 is decoding.
- Small kernel as first written (the span's length as the loop bound): 15.0 ms a one-token
  pass; with a fixed bound: 7.0 ms. With only one multiply-add a span: 4.8 ms, so most of a
  decode pass's matrix time is decoding weights and per-span overhead, not multiplying.
- Rows a threadgroup of the small kernel (spans a thread 1, 4, 8, 16, as many as fit): one
  row a pass 9.0, 6.6, 6.1, 6.9, 6.9 ms; eight rows a pass 18.8, 15.9, 16.8, 20.0, 20.0 ms.
  4 is committed.
- Partial-results buffer of 2, 8, 32 segments a token of the largest batch: prefill
  attention 144, 117, 117 ms at the last full pass. 8 is committed.

**What is left**, by what the profile says is largest:

- Decode: the weight decoders read a byte at a time and decode every weight to a float
  before multiplying (about 5 of the 6.6 ms). Reading words, and for the block formats
  summing the quantised values against the activations and scaling once a block, would cut
  it; the second changes the order of summation in both kernels.
- Prefill: attention (10 to 118 ms a pass) is now larger than the matrices (69 ms) at long
  contexts; then the tile kernel itself (finding 23).
- Eight rows decoding together: matrices 15.9 ms, attention 4.0 ms a pass.

### Step 4: the default size of the KV pool (2026-12-11, commit 2ace16f, local)

Tier 0 was 1 GiB unless `--kv-memory-mb` said otherwise. With no size given it is now what
`--parallel` sequences of `--context` tokens need to stay under the critical watermark (at
which a sequence is preempted), and **at most 1 GiB, as before, unless one sequence needs
more** (`automatic_tier0_blocks`, `crates/engine-scheduler/src/launch.rs`). So the default
only ever got smaller, except for a model whose single sequence did not fit 1 GiB, which was
refused before and now gets what one sequence needs. `LaunchOptions::kv_memory_bytes` is an
`Option` for this (the cross-crate change: `engine-scheduler`, `engine-cli`, and the tests of
`engine-server`). A size that is given is used as before.

Worth knowing: at the defaults (16 sequences of 4,096 tokens) a model with large blocks does
not get room for all 16 at full length (an 8B model with half-float keys and values would
need about 9 GB); it gets 1 GiB as before, and the cache evicts and preempts as it does with
any size.

Checked on 2ace16f's code (macOS, working tree, before the commit):

- `cargo fmt --all -- --check` clean; `cargo clippy --workspace --all-targets -- -D warnings`
  clean; `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p engine-scheduler -p engine-cli`
  clean.
- `cargo test --workspace`: **292 passed, 0 failed, 24 ignored** (41 suites). New: a unit
  test of the rule and `without_a_size_the_pool_is_what_the_sequences_need`
  (`crates/engine-scheduler/tests/launch.rs`).
- `cargo test --release -p engine-scheduler --locked --test zero_alloc`: 1 passed.
- Mutations 105 to 107 (`scripts/mutation-check.py 105 106 107`): 3 caught; sources restored
  (107 in all).
- Footprint (`scripts/bench-llamacpp.py --backends gpu --repeats 1 --system-tokens 600
  --max-tokens 32`, no size given, `--context 1016 --parallel 8`): **440 MiB** (1,451 MiB
  before this step; llama.cpp 484 MiB in the same run). At `--context 4512 --parallel 8`
  with no size given: 805 MiB (785 MiB with the 432 MiB the benchmark gives).
- **Not run:** either CI script, the Linux leg.

### Decode on Metal: the matrix kernels again (2026-12-11, commit 9e15322, local)

Owner, 2026-12-11 about 13:00 PST, asked whether to go on to Vulkan (step 5) or to close the
decode gap on Metal first: **"Metal decode first"**. This is the first part of that: the
matrix products, which were 6.6 of a one-token pass's 9.6 ms.

What changed, all in `engine-backend`'s Metal backend and `shaders/metal`:

- `dequant.metal` (rewritten): the decoders read **four bytes at a time** and turn each byte
  into a weight with one fused multiply-add, `fma(scale, byte, bias)`; where the reference
  computes `(q - k) * d` they compute `fma(d, q, -(k * d))`, which is the same number (`k * d`
  is exact, and the sum is rounded once). Q5_0's fifth bits are spread to four bytes with one
  multiplication. A block's scale is a half float, now converted by the GPU's own instruction
  (the exact integer decoder cost 0.7 ms a pass); **the backend checks that conversion
  against the exact one for all 65,536 halves when the kernels are compiled** and refuses the
  GPU, naming the first wrong half, if any differs (`Gpu::check_half_conversion`,
  `metal/gpu.rs`).
- **The one order of summation is now by chunks of 64 columns** (was spans of 32): a chunk's
  sum starts at +0 and takes its columns in order with fused multiply-adds; the chunks are
  added in order, the bias last. Both families keep to it, so a token's logits are still the
  same bits whatever else is in the batch.
- `fused_dequant_gemv.metal` (rewritten): one threadgroup computes a few rows for **one**
  token; each thread decodes one row's chunk of 64 columns and sums it; then the first
  threads add a row's chunks each. The backend sizes the threadgroup so that every thread has
  exactly one chunk where it can (`gemv_shape`, `metal/mod.rs`: 16 rows and 224 threads for
  896 columns, 8 rows and 608 threads for 4,864). Threads of a SIMD group run in step, so a
  SIMD group with idle threads, or a thread with a long loop, is what cost time before.
- **The small-batch kernels are now used for up to 24 tokens** (was 8), `GEMV_TOKENS`: a
  pass's matrices take 2.4 ms for one token and about 0.75 ms for each further one, against
  22 ms for anything up to a tile's 32 tokens with the tile kernels.
- `fused_dequant_gemm.metal`: the same tile kernel, over chunks. Its speed is unchanged.
- `MetalBackend::with_small_threadgroups` (hidden from the documentation, for tests): holds
  the small-batch kernels' threadgroups to a given number of threads, so that the path where
  a row has more chunks than a threadgroup has threads (a row of more than 65,536 columns at
  1,024 threads) can be tested.

Checked on 9e15322's code (macOS, working tree, before the commit):

- `cargo fmt --all -- --check` clean; `cargo clippy --workspace --all-targets -- -D warnings`
  clean; `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p engine-backend` clean.
- `cargo test --workspace`: **295 passed, 0 failed, 25 ignored** (41 suites).
- `cargo test -p engine-backend --test metal_parity`: **14 passed**. New or wider:
  `several_decode_rows_of_one_sequence` now runs **every weight format** (it ran Q8_0 only)
  with batches of 1, 19 and 37 tokens, both sides of the 24; `rows_that_end_inside_a_chunk`
  (rows of 80, 112, 48 and 72 columns in the plain formats; no test had a row that was not
  whole chunks); `a_row_of_more_chunks_than_a_threadgroup_has_threads` (Metal only).
- Vulkan (`VORTEX_VULKAN_LOADER=/opt/homebrew/lib/libvulkan.dylib cargo test -p
  engine-backend --test vulkan_parity -- --include-ignored --test-threads=1`, MoltenVK): **14
  passed**, with the two shared tests above. No Vulkan code changed.
- Real model (`VORTEX_TEST_MODEL=<Qwen2.5-0.5B Q4_K_M> cargo test --release -p engine-backend
  --test real_model_parity -- --ignored --nocapture metal`): `f32` keys and values 3.91e-5,
  half floats **8.33e-3** (5.48e-3 before; finding 10 now says so), same token at 13 of 13
  steps.
- `cargo test --release -p engine-scheduler --locked --test zero_alloc`: 1 passed; `cargo
  test --release -p engine-backend --test zero_alloc`: 1 passed (Metal), 1 ignored (Vulkan).
- Mutations (`scripts/mutation-check.py 33 34 35 36 37 92 ... 104 108 ... 121`): **32
  caught, 0 not caught** in the end; sources restored each time (121 in all). 35 and 98 to
  104 were rewritten for the new code, 108 to 121 are new. Two were **not caught at first**:
  108 as first written (multiply and add in place of the fused multiply-add) is not a break,
  the compiler fuses the two and the bits are the same, so it was replaced by one that takes
  a chunk's columns in another order; 110 (the threads are told there are twice as many of
  them) showed that no test reached the path where threads take a row's chunks in turns,
  which is what the constructor and the test above were added for.
- `vortex bench`, one request with a 4,003-token system prompt: the same output digest as
  before (`8c6a66770947a7cb`); eight requests likewise (`2701da0ff0ae9f9a`). The digest is
  of the generated tokens, and that is what 9e15322's commit message means by "output
  unchanged, bit for bit": the logits moved in their last bits with the new order of
  summation, as the real-model figures above show.
- **Not run:** either CI script (they run before a push), the Linux leg.

Benchmark again (14:54 PST, same command, GPU only, medians of 3 alternating runs; compute
scaled 11.1x over 12 processes just before; memory pressure level 2 with 45 % free, where it
was level 1 with 55 % at the first benchmark: a 30 GB virtual machine and a 5.7 GB Python
process that are not this work's; swap unchanged at 4.6 of 6.1 GB; all six servers exited 0):

| Workload | Measure | vortex before | now | llama.cpp now |
| :--- | :--- | ---: | ---: | ---: |
| single | prompt tokens/s | 3,358 | 3,373 | 9,627 |
| | decode tokens/s at that context | 102.7 | **186.4** | 327.0 |
| shared | wall time | 4.13 s | **3.09 s** | 4.19 s |
| | first token, median / last | 1.31 / 1.31 s | 1.31 / 1.31 s | 1.76 / 3.12 s |
| shared-again | wall time | 2.75 s | 1.83 s | 1.19 s |
| | generated tokens/s, all 8 | 331.3 | 499.6 | 813.8 |
| short | generated tokens/s, all 8 | 212 | 364 | 408 |
| memory | | 785 MiB | 783 MiB | 1,487 MiB |

Profile (same temporary patch; never committed):

| | before | now |
| :--- | ---: | ---: |
| prefill pass of 512 tokens: matrices | 69 ms | 69 ms |
| decode pass at 4,040 context: matrices | 6.6 ms | **2.4 ms** |
| decode pass: attention | 1.8 ms | 1.8 ms |
| decode pass: everything else | 1.2 ms | 1.2 ms |
| eight decode rows a pass: matrices | 15.9 ms | 7.6 ms |
| sixteen decode rows a pass: matrices | 22 ms (tile kernels) | 14.1 ms |

A one-token pass by kernel now (5.35 ms of GPU time; llama.cpp's whole token is 3.1 ms):

| Kernel | Calls | Each | Together |
| :--- | ---: | ---: | ---: |
| gate, up (4,864 x 896, Q5_0) | 48 | 16.6 us | 0.80 ms |
| q, o (896 x 896) | 48 | 7.3 us | 0.35 ms |
| down (896 x 4,864, Q4_K and Q6_K) | 24 | 23 to 27 us | 0.60 ms |
| k, v (128 x 896) | 48 | 6.5 us | 0.32 ms |
| logits (151,936 x 896, Q8_0) | 1 | 302 us | 0.30 ms |
| `paged_attention_v2` | 24 | 45.5 us | 1.09 ms |
| `fused_rmsnorm_residual` | 49 | 18.9 us | 0.93 ms |
| `paged_attention_combine` | 24 | 28.9 us | 0.69 ms |
| `kv_store`, `rope_inplace` (twice), `swiglu` | 96 | 2.5 to 3.2 us | 0.27 ms |

What was measured on the way, on this GPU (each a profile of the same request), and is worth
knowing for the next kernel:

- An empty kernel costs about 2 us a call; a one-token pass has 362 calls.
- A float4 operation costs as much as four scalar ones, so vectors do not help; shuffles and
  splats are free.
- A loop whose bound is not a constant is not unrolled and costs several times a fixed one.
- Many live sums in one thread (64) are slower than few.
- Summing the quantised values and scaling once a block (in place of decoding every weight)
  made the one-token kernel a little faster and the tile kernel 20 % slower; not kept.
- Four partial sums a chunk, added at the end: slower in both kernels.
- A threadgroup that computes four tokens at once (weights decoded once for the four): 11 to
  13 ms for eight rows a pass, against 7.6 ms with one token a threadgroup; not kept.
- Two or four rows a thread: within 0.15 ms of one row a thread at one token; not kept, for
  the simpler kernel.

**What is left for decode on Metal**, by the table above: `fused_rmsnorm_residual` runs one
SIMD group a token, 28 elements a thread (a threadgroup as wide as the hidden size, the
SIMD groups' sums reduced by a second `simd_sum`, should bring it near the small matrix
calls' 7 us); `paged_attention_combine` has every one of a head's 64 threads recompute the
segments' maxima and `exp` (one threadgroup a head, the segments' worths computed once into
threadgroup memory, each thread then adding in the same order, gives the same bits);
`paged_attention_v2` has loops with variable bounds over a head's dimensions and a block's
tokens. After those, the number of calls itself (362 x 2 us).

### Decode on Metal: the norm and attention kernels (2026-12-11, commit e2a9a82, local)

The rest of "What is left for decode on Metal" above, in its order.

- `rmsnorm.metal`: **one threadgroup as wide as the hidden size** (28 SIMD groups of 32 for
  896 elements, so a thread has one element; `norm_groups`, `metal/mod.rs`) in place of one
  SIMD group whose threads took 28 elements each. Each SIMD group's sum of squares goes to
  threadgroup memory and one more `simd_sum` adds those. **The sum of squares is therefore
  taken in a new order**, which the hidden size and the device decide and nothing else in
  the batch does. 18.9 us a call became 3.8 us; a prefill pass is unchanged.
- `paged_attention_combine` (in `paged_attention.metal`): one threadgroup a (head, token),
  a thread a dimension. Every SIMD group finds the largest maximum; then, **eight segments
  at a time**, the first eight threads compute a segment's worth `exp(m_i - M)` each into
  threadgroup memory and every thread adds the eight to its dimension's sums, in the
  segments' order. Before, each of a head's 64 threads computed all the worths itself. The
  sums are taken in the same order as before, so **the bits are the same**. 28.9 us a call
  became 7.2 us (6.5 us with sixteen segments at a time; eight is kept because the
  602-token test then runs two strips, the second a short one).
- `paged_attention_v2`: the loop over a key's dimensions runs 32 at a time and the loop over
  a block's tokens 16 at a time, each with a remainder loop, in the same order: **the same
  bits**. The compiler unrolls a loop whose bound is a constant and not one whose bound is a
  parameter. 45.5 us a call became 15.8 us, and the attention of a prefill pass at 4,000
  tokens 74 ms where it was 117 ms.

Checked on e2a9a82's code (macOS, working tree, before the commit):

- `cargo fmt --all -- --check` clean; `cargo clippy --workspace --all-targets -- -D warnings`
  clean; `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p engine-backend` clean.
- `cargo test --workspace`: **296 passed, 0 failed, 25 ignored** (41 suites); among them
  `metal_parity`, 14 passed. New: a unit test of `norm_groups`.
- Real model (same command): `f32` keys and values 3.81e-5, half floats 8.48e-3 (finding 10),
  same token at 13 of 13 steps. The same two figures after the norm change alone and after
  all three.
- **Bit for bit**, by a hash of every logit of every decode row (added to the experiment
  build for this; it is in the session's scratchpad patch, not in the repository): one
  request with a 4,003-token system prompt gives the same hash before and after the new
  combine kernel (`dce83b8d5935fdd5`, rows hashed in order), and the same before and after
  the new attention kernel and the final combine kernel (`d8fff18b9f5626cb`, rows hashed in
  any order); eight requests at once likewise (`39d7f335427e48d6`, three runs before, one
  after) and sixteen (`7d2e24e58bdca6f6`). The eight- and sixteen-request hashes repeat from
  run to run although the batches are made up differently each time, which is the
  bit-for-bit guarantee seen on a real model.
- `cargo test --release -p engine-scheduler --locked --test zero_alloc`: 1 passed; `cargo
  test --release -p engine-backend --test zero_alloc`: 1 passed (Metal), 1 ignored (Vulkan).
- Mutations (`scripts/mutation-check.py 92 93 94 95 96 97 122 123 124 125 126 127 128 129`):
  **14 caught, 0 not caught**; sources restored (129 in all). 94 and 95 were rewritten for
  the new code, 122 to 129 are new.
- **Not run:** either CI script (they run before a push), the Linux leg, the Vulkan tests
  (no Vulkan or shared code changed since they passed on 9e15322's code).

Benchmark again (15:14 PST, same command, GPU only, medians of 3 alternating runs; compute
scaled 11.0x over 12 processes just before; memory pressure level 2, 45 % free, swap 4.6 of
6.1 GB, as at 14:54; all six servers exited 0):

| Workload | Measure | vortex this morning | after the matrix kernels | now | llama.cpp now |
| :--- | :--- | ---: | ---: | ---: | ---: |
| single | prompt tokens/s | 863 | 3,373 | 4,105 | 9,476 |
| | decode tokens/s at that context | 19.4 | 186.4 | **285.6** | 329.7 |
| shared | wall time | 12.21 s | 3.09 s | **2.46 s** | 4.23 s |
| | first token, median / last | 5.20 / 5.20 s | 1.31 / 1.31 s | 1.06 / 1.06 s | 1.77 / 3.17 s |
| shared-again | wall time | 7.55 s | 1.83 s | 1.40 s | 1.14 s |
| | generated tokens/s, all 8 | 120.7 | 499.6 | 653.5 | 850.9 |
| short | generated tokens/s, all 8 | 197 | 364 | **484** | 412 |
| memory | | 871 MiB | 783 MiB | 785 MiB | 1,488 MiB |

So on this model and machine vortex is now ahead of llama.cpp where eight requests share a
new prompt (1.7x) and where eight short ones decode together, and behind it on a single
request (prompt 2.3x, decode 1.15x) and where eight decode over a cached prompt (1.3x).

Profile (same temporary patch; never committed):

| | this morning | after the matrix kernels | now |
| :--- | ---: | ---: | ---: |
| prefill pass of 512 tokens: matrices | 294 ms | 69 ms | 68 ms |
| prefill pass: attention, first to last pass | 32 to 479 ms | 10 to 118 ms | 7 to 74 ms |
| decode pass at 4,040 context: matrices | 8.1 ms | 2.4 ms | 2.4 ms |
| decode pass: attention | 41.6 ms | 1.8 ms | 0.55 ms |
| decode pass: everything else | 1.2 ms | 1.2 ms | 0.46 ms |
| eight decode rows a pass: matrices / attention / else | | 7.6 / 4.0 / 1.2 ms | 7.7 / 1.7 / 0.5 ms |
| sixteen decode rows a pass | | 14.1 / 6.1 / 1.3 ms | 14.1 / 3.1 / 0.6 ms |

A one-token pass by kernel now (3.43 ms of GPU time in 362 calls; llama.cpp's whole token is
3.0 ms):

| Kernel | Calls | Each | Together |
| :--- | ---: | ---: | ---: |
| gate, up (4,864 x 896, Q5_0) | 48 | 17.3 us | 0.83 ms |
| q, o (896 x 896) | 48 | 7.5 us | 0.36 ms |
| down (896 x 4,864, Q4_K and Q6_K) | 24 | 23 to 27 us | 0.60 ms |
| k, v (128 x 896) | 48 | 6.8 us | 0.33 ms |
| logits (151,936 x 896, Q8_0) | 1 | 304 us | 0.30 ms |
| `paged_attention_v2` | 24 | 15.8 us | 0.38 ms |
| `fused_rmsnorm_residual` | 49 | 3.8 us | 0.18 ms |
| `paged_attention_combine` | 24 | 7.2 us | 0.17 ms |
| `kv_store`, `rope_inplace` (twice), `swiglu` | 96 | 2.5 to 3.2 us | 0.27 ms |

**What is left on Metal**, by these tables:

- Decode: the matrices are 70 % of a pass, gate and up most of all (the logits kernel does
  its weights in 2.2 ns a thousand, gate and up in 3.8 ns: Q5_0's decoding, or the larger
  threadgroup). Then the calls themselves: an empty kernel costs about 2 us and a pass has
  362, so 0.7 ms; q, k and v (and gate and up, and the two rotations) do not depend on each
  other and could run as concurrent dispatches, or be merged.
- Many rows decoding together: the matrices grow by 0.75 ms a row (7.7 ms at eight rows,
  where llama.cpp's whole pass is about 9.4 ms for eight tokens). A kernel that decodes the
  weights once for several tokens was slower when tried (see the matrix kernels' section);
  the tile kernel's way of sharing decoded weights through threadgroup memory, at a smaller
  tile, has not been tried.
- Prefill: the tile kernel (68 ms a pass of 512 tokens, where llama.cpp's whole pass is 54
  ms) and finding 23; attention is 74 ms at the last pass of a 4,000-token prompt.

### Step 5: the Vulkan kernels for decode, and barriers only where two commands need an order (2026-12-11, commit ef35195, local)

Owner, 2026-12-11: "Vulkan next" (speed-plan step 5), then, while that was being checked,
"Do the barrier tracking too". One code commit holds both, because both rewrite
`crates/engine-backend/src/vulkan/gpu.rs`.

**The kernels.** The Vulkan backend's GLSL now mirrors the Metal kernels of e2a9a82:

- `shaders/vulkan/dequant.glsl` (new): the eight weight decoders, a word at a time, shared by
  `fused_dequant_gemv.comp` (small batches: a work group sums whole rows through `shared`
  memory) and `fused_dequant_gemm.comp` (new; tiles of 64 rows by 32 tokens, 128
  invocations). Both cut a row in chunks of 64 columns and add in the same order, so a
  token's logits are the same bits whatever else is in the batch.
- `rmsnorm.comp` a work group wide; `paged_attention.comp` in segments of 64 positions
  (`paged_attention_v2`) with `paged_attention_combine.comp` (new); `paged_attention_v1`
  is gone. `crates/engine-backend/src/segments.rs` (new) is the segment arithmetic both GPU
  backends share (moved out of `metal/mod.rs`); `first_wrong_half` moved to `f16.rs`.
- Three specialization constants: 0 the work-group size (multiples of 32, at most 1,024 or
  what the device allows), 1 whether the device's `unpackHalf2x16` may be used, 2 whether
  its `fma()` may be. No optional device feature, no subgroup operations.
- **Two start-up checks, each with an explicit warning and a slower exact path**
  (`half_selftest`, `fma_selftest`; the loop self-test of finding 21 is the third): the
  device converts all 65,536 half floats, and runs 4,096 multiply-adds on floats and on
  `vec4`, and the host compares. Mesa 22.3's llvmpipe fails both (half 0x0001 comes out as
  1e-45, and its `fma()` is not fused), so there the kernels convert in integer arithmetic
  and round every product and sum (`precise`). MoltenVK passes both. Why `fma()` at all:
  with `precise` products and sums the MoltenVK tile kernel was three times slower (a
  prefill pass of 247 ms against 79 ms), and Vulkan lets `fma()` be unfused, so it cannot be
  trusted unchecked.
- The loop limit of finding 21 is worked out again per kernel (`combine_loop_rounds`,
  `attention_loop_rounds`, `tile_loop_rounds`, `small_batch_loop_rounds`,
  `norm_loop_rounds`); see finding 21 for where the limit now lies.
- `scripts/build-shaders.sh` compiles 25 SPIR-V modules (glslang 11:12.0.0).

**Barriers.** A batch used to record a memory barrier after every kernel call and every
copy. On MoltenVK a barrier costs about 10 us and a kernel call about 4 us, and a one-token
batch of the benchmark model has 362 calls. Now (`Pass::command`, `struct Uses`):

- A barrier is recorded only before a command that writes a buffer used since the last
  barrier, or reads one written since it. Two reads need none. The list of buffers in use
  holds 16 entries and no heap memory; a command it has no room for gets a barrier first.
  The decision is made before anything is noted, the barrier is recorded before the
  command, and the command's buffers are noted after it, in one function.
- Which buffers a kernel may write is read from the SPIR-V module the device is given
  (`written_bindings`: a binding is read only if every variable at it, or every member of
  its block, is `NonWritable`; anything not recognised counts as written; a storage buffer
  without a binding, or bound past what the backend binds, is a `ShaderCompile` error).
- A batch opens with a barrier (so block copies submitted earlier on the same queue come
  first) and closes with one to the host stage. **The closing one is new behaviour beyond
  the tracking:** the Vulkan specification says waiting for a fence does not by itself make
  device writes visible to host reads, and the old code had no such barrier. Nothing was
  observed to go wrong without it.
- A layer has 11 barriers where it had 15: the three attention projections, the two
  rotations, and gate and up need none between them. Nine a layer, two for each attention
  call, three for the logits: 267 for a one-token batch of the 24-layer model, where a
  barrier after every command was 364. Eleven is also the length of a layer's chain of
  dependencies, so reordering these kernels cannot do better.

**How it is tested, given that no driver here shows a missing barrier.** MoltenVK 1.4.2
runs a batch's dispatches one after another in one Metal encoder and llvmpipe walks the
command list in order, so results cannot show a missing barrier on either. So:

- `Uses` is tested without a device against a slow checker over 2,000 random batches
  (every conflicting pair has a barrier between; a barrier stands only where there is a
  conflict or no room), and by hand-written cases.
- `written_bindings` is tested on hand-built SPIR-V and against a literal table of what
  each of the 25 shipped kernels writes.
- A hidden, off-by-default record of what a batch gives the device (`Recorded`,
  `VulkanBackend::trace_commands` / `take_commands`, both `#[doc(hidden)]`): every barrier
  with its four masks and every command with its buffers, in order. `vulkan_parity`'s
  `commands_that_share_a_buffer_are_ordered_and_no_others` runs six batches (prefill,
  decode, mixed, one and several attention calls a layer) and checks every pair of
  commands, the masks, the number of buffers each kernel reads and writes, that no barrier
  follows another, and the exact count. Three device tests in `gpu.rs` do the same for
  copies, for the three start-up batches, and for a kernel built from a module other than
  the shipped one.
- **What none of this can show:** that the driver was given what the record says (the
  record is written beside the Vulkan call, not by the driver). That takes Vulkan's
  validation layer with synchronization validation, which is not installed here (finding
  25).

**Checked** (2026-12-11, on the working tree that became ef35195):

- `cargo fmt --all -- --check` clean; `cargo clippy --workspace --all-targets -- -D warnings`
  clean; `cargo test --workspace`: 307 passed, 0 failed, 34 ignored.
- MoltenVK 1.4.2 on the M4 Max (`VORTEX_VULKAN_LOADER` set, `--include-ignored
  --test-threads=1`): `engine-backend` library 48 passed; `vulkan_parity` 19
  passed; `metal_parity` 15 passed; `zero_alloc` (release) 2 passed: the Vulkan decode loop
  still allocates nothing. The device reports half floats converted by the device, sums
  fused, loops not cut short.
- Mesa 22.3 llvmpipe in `vortex-ci-vulkan:1.100.1`, working tree mounted read-only:
  `build-shaders.sh --check` (25 modules match), library 42 passed, `vulkan_parity`
  19 passed, `zero_alloc` 1 passed. The device reports half floats converted in integer
  arithmetic, sums in two steps, loops ended after 65,535 rounds; a context of 1,400 tokens
  is within 3.3e-6 of the CPU reference (it was refused beyond 1,235); rows of 22,272
  columns are right and of 22,336 refused.
- Real model on MoltenVK (`real_model_parity ... vulkan`, Qwen2.5-0.5B Q4_K_M, every logit,
  13 steps): `f32` keys and values 4.32e-5, half-float 5.85e-3, the same token at 13 of 13
  steps. Gate 4's Vulkan test (`gate4 -- --ignored`) passes.
- `scripts/mutation-check.py`: now 213 mutations. Run on this work: 58 for the kernels and
  the code they share (numbers 29, 38 to 54, 57, 91, 92, 98, 122, 131 to 165), all caught;
  48 for the barriers (166 to 213): all 48 caught, and one added after the second review (212), caught. The tree was unchanged after each run. Not in
  the list: removing the check for an instruction of no words in `written_bindings` would
  make its test loop for ever and the script wait 15 minutes; the test covers it.

**Speed** (M4 Max, `vortex bench --context 1024 --parallel 2 --requests 1 --concurrency 1
--system-tokens 400 --max-tokens 32`: 453 prompt tokens, 22 generated; output digest
`5b117a7dd26ead2b` in every run of every build, Vulkan and Metal):

| Build | First token | Request | A decoded token |
| :--- | ---: | ---: | ---: |
| Vulkan before this step (old kernels) | 2,312 ms | 9,870 ms | about 336 ms |
| New kernels, `precise` sums, barrier after every command | 247 ms | 453 ms | about 9.8 ms |
| New kernels, checked `fma()`, barrier before every command | 80 to 86 ms | 238 to 327 ms, median 258 | median 8.47 ms |
| New kernels, checked `fma()`, tracked barriers (ef35195) | 79 to 80 ms | 221 to 238 ms | 6.7 to 7.6 ms |
| Metal, same runs | 76 to 78 ms | 142 to 150 ms | 3.2 to 3.4 ms |

The last three rows are from one sitting (17:05 to 17:15 PST, scaling check 10.1 to 10.8,
memory pressure level 1, 3.1 GB of swap in use, which is this machine's state all day). The
"barrier before every command" build was a temporary one for this comparison (one line
changed, built into `target/profile-tmp`, the source restored and its checksum compared):
six runs of each, alternating, medians 8.47 and 7.41 ms a decoded token, so tracking saves
about 1.06 ms a token, which is what 97 barriers at about 10 us predicts. Decode on Vulkan is
now about 135 to 150 tokens a second where Metal is about 300; what is left is the cost of a
call on MoltenVK (362 dispatches and 267 barriers a token), not the kernels.

**Slow runs, explained as far as they can be.** One early Vulkan run took 1,259 ms instead
of about 453, and one of the runs above 2,229 ms instead of about 235. A series of 40 runs
of each backend, alternating, straight afterwards showed the same on **Metal** (three runs
of 810 to 1,120 ms against a best of 142) and a stretch where both backends ran at half
speed together; the machine was in use (another process at 143 % of a core, the window
server at 30 to 45 %, scaling check down to 8.9). Every digest was right. So these are the
machine, not the Vulkan backend; that series is not used for any number here.

**Research and review** (four multi-agent runs, read-only, on snapshots of the sources):
the Vulkan specification's rules for two commands of one command buffer (submission order
gives no memory order; read-after-write and write-after-write need a memory dependency,
write-after-read only an execution dependency, which the stage masks give; one global
barrier orders everything before it against everything after it, so the list may be cleared
there), MoltenVK's and llvmpipe's behaviour, an independent map of every kernel's buffers,
and an attack on the design before it was written, which found one real hole (a full list
could lose the uses of the command it was full for; fixed by deciding before noting). Then
two reviews of the code, each finding checked by a second agent: no ordering defect; the
first found test gaps (nothing saw a barrier's masks; a barrier recorded after its command
looked the same; the start-up batches were never looked at; `written_bindings` could miss a
second variable at a binding and loop on a cyclic array type), all fixed; the second:
the fixes hold, all 48 barrier mutations are caught by reasoning as well as by
running them, and two small points, both fixed (a doc sentence of `written_bindings` that
promised an error it does not give for modules in forms it does not read; no test showed
that the record of commands is off until asked for).

### Step 6: the CPU backend on several threads (2026-12-12, commits 1def7c9 and d73836f, local)

Owner, 2026-12-12: "Step 6 next". The plan's words: "CPU reference backend on several
threads, still the numerical reference."

**What changed.**

- `crates/engine-backend/src/cpu/workers.rs` (new): `Workers`, the calling thread and
  `n - 1` threads started with the backend. `run(parts, work)` gives each part to exactly one
  thread and returns when all are done. Handing work out is a counter of pieces of work, a
  counter of parts and a count of threads still busy, all atomics on memory that exists
  since start-up: no allocation, no lock. An idle thread looks for work for 200 us (the next
  matrix product of a batch follows within microseconds), giving its processor to any
  thread ready to run (`yield_now`; d73836f, see "What the local CI found"), and then parks. A panic in a part reaches
  the caller after every thread has finished; the threads go on. `Parted` is a slice whose
  parts write disjoint places (bounds checked). `default_threads()`: the performance cores
  on Apple Silicon (`hw.perflevel0.physicalcpu`), elsewhere `available_parallelism` less
  one (d73836f), at least one. At most
  `MAX_THREADS` (1,024); none or more is a `Config` error.
- `cpu/mod.rs`: three steps are shared out, the ones that take the time. A matrix product by
  rows (at least 16 rows a part, four parts a thread, each thread its own buffer for a
  decoded weight row); attention by token and head of keys (each thread its own buffers
  for a head's keys or values and for the scores); the activation by token. The rest
  (norms, rotation, storing keys and values, residuals, embeddings) is one thread as before.
- **Still the reference.** Every output is one dot product, or one head's attention, computed
  by the same code in the same order whichever thread does it; nothing is a sum of what
  several threads did. So the logits are the same bits for any number of threads.
  `CpuBackend::with_simd` (what the parity tests use) is one thread; `CpuBackend::new` uses
  `default_threads()`; `CpuBackend::with_threads` chooses.
- `engine-scheduler`: `LaunchOptions::cpu_threads`; the device line reads "neon kernels, 12
  threads". `engine-cli`: `--threads N`; 0 is refused, and so is the option with `--backend
  metal` or `vulkan`; with `--backend auto` on a machine that gets a GPU backend it is logged
  as a warning that the number is used only if the engine falls back to the CPU.
- No new crate.

**Checked** (2026-12-12, on the working tree that became 1def7c9):

- `cargo fmt --all -- --check` clean; `cargo clippy --workspace --all-targets -- -D warnings`
  clean; `cargo test --workspace`: 318 passed, 0 failed, 34 ignored (it was 307).
- New tests. `workers.rs` (9): every part once for 1, 2, 3 and 8 threads; the started
  threads take parts; no two parts at once with one thread number; work after the threads
  have parked; a panic on the caller's part, on a started thread's, and on every part, each
  followed by sound work; work from another thread than the one that built the pool; bounds
  of `Parted`; none and too many threads refused, and dropping ends the threads. Run 150
  times in debug and release builds without a failure.
  `tests/cpu_reference.rs`: `the_results_do_not_depend_on_the_number_of_threads` (three
  models: f32 with a vocabulary of 83 rows so that a part is ragged, q8_0, q4_K; scalar and
  NEON; both KV types; 2, 3, 7 and 16 threads, each twice, against one thread: the logits of
  13 decode rows and every byte of the pool **equal**, not close) and
  `a_backend_needs_a_thread_and_the_default_has_them_all`.
- No allocation: `engine-backend/tests/zero_alloc.rs` runs the loop on four threads too (its
  counter sees the thread that shares the work out); `engine-scheduler/tests/zero_alloc.rs`,
  whose counter is the whole process's, now runs a four-thread backend on any machine: 0.
  Both also in release builds.
- MoltenVK and Metal (`--include-ignored --test-threads=1`): library 57 passed,
  `vulkan_parity` 19, `metal_parity` 15, `zero_alloc` (release) 2. Their reference is the
  one-thread backend, unchanged by construction.
- Linux (aarch64, 8 processors, `vortex-ci-vulkan:1.100.1`, tree mounted read-only): clippy
  clean; `engine-backend`, `engine-scheduler`, `engine-cli` tests and the two `zero_alloc`
  and `cpu_reference` in release: 148 passed, 0 failed.
- `scripts/mutation-check.py`: 235 mutations now. Run: the ten older CPU ones (18 to 27; 23's
  pattern had to follow the code), 214, and the 21 new ones (215 to 235): **all 32 caught**,
  tree unchanged. Three of the new ones (threads sharing a buffer) are caught only by the
  thread test and by timing; they were caught in this run.
- An independent read of the change (one agent, read-only): no interleaving found that runs
  a part twice, skips one, lets `run` return early, uses the closure after `run` returned or
  loses a wake-up; no change of arithmetic; no allocation or lock on the path. It found a
  flag left set when parts panic on the caller's thread and on another in one piece of work
  (the next sound piece of work would have panicked), no upper bound on the number of
  threads, the silent `--threads` with `--backend auto`, the engine's allocation test having
  no started thread on a one-processor machine, the order of unpark and join when the pool
  is dropped, and a comment that promised more than the code does. All fixed, each with a
  test where one is possible. Nothing was run by the reviewer: no Miri, loom or thread
  sanitizer has seen this code (they would need a nightly toolchain or a new crate).

**Speed** (M4 Max, the short benchmark of "Step 5": 453 prompt tokens, 22 generated, output
digest `5b117a7dd26ead2b` in every run at every number of threads):

| Threads | First token | Request | A decoded token |
| ---: | ---: | ---: | ---: |
| 1, before this step | 9.15, 9.25 s | 11.35, 11.45 s | about 100 ms |
| 1 | 9.48 s | 11.70 s | about 101 ms |
| 12 (the default here) | 0.85, 0.87 s | 1.10, 1.11 s | about 11 ms |

Those are from a free machine (scaling check 11.3). About 10.7 times faster to the first
token and 9.2 times a decoded token on 12 threads. A second series an hour later, with the
machine in use (scaling check 8.7 to 9.4), alternating 12 threads with the others: 12
threads 0.98 to 1.08 s to the first token (six runs); 1: 9.60 s; 2: 5.07 s; 4: 2.54 s; 8:
1.32 s; 16: 1.05 s (the four efficiency cores add nothing). Against llama.cpp on its 12
threads (the comparison of "After Phase 4: speed", not run again): it decoded 123 to 193
tokens a second where this backend now does about 90, and prefilled 445 to 486 tokens a
second where this does about 530 on this shorter prompt, so the numbers are not like for
like and the comparison script should be run again before any claim.

**What the local CI found (d73836f).** The Linux leg failed on the record commit after
1def7c9: `engine-server`'s `seeds_stop_strings_and_the_end_of_a_turn` (a stop string's
cancellation reached the engine after it had computed all 48 tokens) and
`models_health_and_metrics` (the counters read one request short). My ad hoc Linux runs had
not included `engine-server`. Followed up in the Linux container (8 processors), `--test
http` run repeatedly:

| Build | Tests at once | Failed runs |
| :--- | :--- | ---: |
| 1def7c9 (a spinning thread on each of the 8 processors) | parallel | 4 of 18 |
| 1def7c9 | one at a time | 11 of 14 |
| idle threads yield | parallel / one at a time | 0 of 8 / 1 of 8 |
| and 7 threads by default | parallel / one at a time | 2 of 70 / 0 of 30 |
| and the tests' engines on 2 threads (d73836f) | parallel | 3 of 100 |
| the tests' engines on 1 thread (no started thread at all) | parallel | 12 of 200 |
| **8a850e5, the commit before this step** (a clean export) | parallel | **10 of 200** |

My first explanation (ten engines at once, too many threads) was wrong: it failed more
with one test at a time. The cause was a thread of the backend on every processor, each
spinning between pieces of work, so the server's threads and the control thread waited for
a processor (this kernel, 6.12, lets a running thread finish its slice). Two changes: an
idle thread yields, and the default off Apple Silicon leaves a processor. The suite also
runs five to ten times faster for it (0.3 s for the ten tests, from 1.5 to 3 s). What is
left, about one run in twenty to thirty, is in those two tests themselves and was there
before this step: finding 26. After d73836f: workspace 318 passed; the pool's tests 40
times; both `zero_alloc` in release; nine of the thread mutations again, all caught; the
Linux run above again (148 passed); the benchmark again on a free machine (scaling check
10.7): 12 threads 0.86 to 0.91 s to the first token, 1.10 to 1.19 s a request (six runs);
1 thread 9.29 s; 2: 6.85 s; 4: 3.60 s; 8: 1.29 s; 16: 0.90 s; the same digest in all.

**What is left on the CPU** (not started):

- A decoded token is 362 pieces of work; `run` waits for every started thread to have looked
  at each, so a thread that parked or was descheduled holds the call up. On a busy machine
  that is the first thing to cost.
- A weight row is still decoded to floats and then multiplied (llama.cpp multiplies the
  packed integers), and a prefill product still walks all tokens for every row.
- The threads have no quality-of-service class or core affinity: on Apple Silicon the
  scheduler placed them on the performance cores in these runs, which is observed, not
  arranged.

## In flight / interrupted (as of 2026-12-12; superseded by "Start here")

**Nothing is half-written.** The speed plan's six steps are done and committed locally
(Metal: 9af1007, 3e901a8, 2ace16f, 9e15322, e2a9a82; Vulkan: ef35195; CPU threads: 1def7c9,
d73836f). Findings 26 and 27 are fixed in the tests (cc66125 and the commit that holds this line); the working tree is clean there. No server, container or
background run of this work is left running.

Next by the owner's earlier choice, **not started and not to be started without the owner's
word**: Qwen4 support (finding 22). Also the owner's: "What is left on Metal", "What is left
on the CPU", and findings 24 and 25 below (26 and 27 are fixed in the tests).

**Phase 4's plan, kept for the record.** (Owner, 2026-12-11:
"Yes, start Phase 4", on the plan below; the
approval covers adding the `tokio` and `axum` crates and downloading Qwen2.5-0.5B-Instruct's
`tokenizer.json` from Hugging Face to `/Volumes/ARGUS5/AIPROJECTS/vortex-models/`). Starting it
treats Gate 3 as passed on the parity tests; findings 8, 10 and 13 stay open. The commits
went out in one push at the end (2026-12-11 10:49 PST).

The approved plan, in order. A step is done when it says so here.

1. **Groundwork: done** (see "Phase 4" under "Done and verified").
2. **Scheduler core: done** (see "Phase 4" under "Done and verified"). As planned:
   `engine-scheduler`, single-threaded and deterministic: sequences, batch
   building, chunked prefill (at most 512 prompt tokens of a sequence per batch), admission
   with lookahead (waiting requests are begun early so NVMe restores overlap compute; a request
   whose prompt shares a prefix with one still prefilling waits for those blocks to be sealed),
   preemption when the cache asks for it, cancellation. Tested against one-token-per-batch
   decoding.
3. **Engine threads and sampler: done** (see "Phase 4" under "Done and verified"). As planned:
   execution thread fed through the two SPSC rings, sampler (greedy, temperature, top-p,
   seeded), `Engine::start` / `EngineHandle::{submit, metrics, shutdown}`, and a
   counting-allocator test of the decode loop on both threads.
4. **N-gram speculation: done** (see "Phase 4" under "Done and verified"). As planned: a
   draft of k tokens is checked as k + 1 decode rows of one sequence in
   one batch; accepted tokens are committed, the rest rolled back. Off unless enabled, and it
   switches itself off per sequence when too few drafts are accepted. Output must be identical
   with it on or off.
5. **HTTP server: done** (see "Phase 4" under "Done and verified"). As planned:
   `engine-server`: `POST /v1/chat/completions` (SSE and not), `GET /metrics` (Prometheus
   text, written by hand; no `opentelemetry`), `GET /v1/models`, `GET /health`. Built-in ChatML
   and Llama-3 chat templates, picked from the model's own template text. Unsupported request
   fields are a 400. HTTP/1.1 and cleartext HTTP/2 on `127.0.0.1` by default, no TLS.
6. **Command line: done** (see "Phase 4" under "Done and verified"). As planned:
   `engine-cli`: `vortex serve` and `vortex bench`, hand-written argument parser. Real-model
   check with the Qwen GGUF and its `tokenizer.json`.
7. **Gate 4 test, mutation check, CI script, CI on the commit: done** (see "Step 7" and
   "Phase 4's first run on Linux" under "Done and verified"). **Pushed** 2026-12-11 10:49 PST
   (owner: "Yes, push").

Left out by the plan: `opentelemetry`, `clap`, Jinja templates, a tokenizer built from GGUF
metadata, TLS, tool calling.

## Open findings and decisions (the owner decides each; numbered by when found. "Start here" §4 says which are still open)

1. **`io_uring` is not covered by CI** (low; was "has never run", settled by hand 2026-12-10).
   Docker's default seccomp profile refuses `io_uring_setup`, so the four `io_uring` tests stay
   `#[ignore]`d and show as ignored in the Linux leg. They passed on 6f0d397 in a container with
   the seccomp profile off (see "Gate 2"), which the owner approved for that one run. They are
   not rerun automatically: after a change to `engine-kv/src/io/uring.rs` or `tiering.rs`, run
   the command in "How to resume" again (it switches a security setting off for one container,
   so it needs the owner's word each time, or a standing one). Since 2026-12-11 an engine
   can be told to use the thread pool instead (`LaunchOptions::io_engine`, `vortex ...
   --kv-io threads`); in a container with Docker's default seccomp profile, `--kv-dir` needs
   it. Open: whether
   `vortex-engine/scripts/ci-local.sh` should get that as a third leg. The platform default on
   Linux is `io_uring` and fails loudly where it is forbidden; the thread-pool engine has to be
   selected explicitly (`IoEngineKind::ThreadPool`). Tested on one kernel only (6.12, arm64).
2. **RUSTSEC-2024-0436: `paste` is unmaintained** (low; not a vulnerability, not new).
   `paste` 1.0.15 is a compile-time macro crate reached only through `tokenizers` 0.23.2, which
   the specification names; it has been in `Cargo.lock` since Phase 1. cargo-deny reports no
   safe upgrade. The repository's `deny.toml` already carries two entries of this kind, each by
   the owner's decision; this one needs the same decision (an `ignore` entry with a reason, or
   another tokenizer build).
3. **Repository CI and this workspace** (low; was item 6). `scripts/ci-local.sh` does not run
   this workspace, and neither it nor `vortex-engine/scripts/ci-local.sh` runs cargo-deny on
   `vortex-engine/Cargo.lock`; that check is run by hand (last 2026-12-11, with the Vulkan
   crates). Until they are joined,
   `vortex-engine/scripts/ci-local.sh` must be run on every commit that touches `vortex-engine/`
   before it is pushed. Adding cargo-deny to it waits on item 2, because the advisories check
   would fail.
4. **Eviction order** (medium; affects speed, not correctness). §5.1's order, deepest block
   first across the whole tier, is implemented as written (`engine-kv/src/heap.rs`, `before`). It
   makes a long conversation that was used a moment ago lose its last blocks before a short one
   that has been idle for an hour loses anything. Recommended: least recently used leaf first.
   One comparator and its tests change.
5. **`ExecutionBatch` has no sequence ids** (low; Phase 4). §5.2's `sampled_tokens` holds
   `(seq_id, token)` but the batch carries nothing to name a sequence, so the id is defined as
   the row's index in the batch (`engine-proto/src/batch.rs`, module documentation). The
   scheduler maps rows to sequences.
6. **Settled in Phase 3**: the trait has `read_kv_block_async` (device to host).
7. **Minimum Rust version is declared, not tested** (low). `rust-version = "1.85"`; no 1.85
   toolchain is installed, CI uses 1.100.1 and the working tree 1.92.0. Either install 1.85 and
   add a leg, or raise the declared version.
8. **Vulkan: what no machine here could run** (medium; the owner decides whether Gate 3 may
   pass without it). Proven on a software driver and on MoltenVK, as the approved plan said.
   (Since ef35195 a batch has barriers only between commands that share a buffer, which
   matters exactly on such drivers; see finding 25.)
   Not run anywhere: a discrete or integrated GPU with its vendor's driver; Windows; a device
   with a transfer-only queue family (the choice of queues is unit-tested on such a device's
   families, and the copies run on a second general queue on MoltenVK and on the shared queue
   on llvmpipe); an x86-64 build of any of the workspace (both CI legs are arm64).
9. **Phase 4: n-gram speculation** (was item 5). `docs/engine/ROADMAP.md` records +225 % on
   quoting and -10 % elsewhere, so "only behind an acceptance gate"; `CLAUDE.md` has no gate.

10. **Half-float keys and values on real models: backends differ by more than 1e-3** (medium;
    the owner decides what Gate 3 asks). On the two-layer test models Metal and Vulkan are
    within 5.4e-4 of the CPU reference, inside the gate's 1e-3. On real models with the default
    half-float storage the largest logit difference is 3.2e-3 (Metal, SmolLM2-1.7B, 24 layers),
    5.5e-3 (Metal, Qwen2.5-0.5B; 8.3e-3 since 9e15322 and 8.5e-3 since e2a9a82, which
    changed the order the matrix kernels and the norm add in) and 7.0e-3 (Vulkan, both), with the same token chosen at every
    step; with `f32` storage it is at most 1.8e-4. Cause: rounding to a half float is a step
    function, so a value that two backends compute one `f32` bit apart is now and then stored
    one half-float step apart, and 24 layers accumulate those. It is a property of half-float
    storage, not of a backend: the same storage moves the CPU backend's own log-probabilities
    by 0.006 to 0.014 against llama.cpp. Options: keep half floats as the default and read the
    gate as written, on the parity tests (what is implemented); or make `f32` the default
    (twice the KV memory); or state the gate for real models as 1e-3 with `f32` storage and a
    looser bound with half floats.
    **Seen end to end on 2026-12-11** (`vortex bench`, Qwen2.5-0.5B, eight greedy replies
    after a 4,000-token system prompt): the CPU backend with half floats, the CPU backend
    with `f32` and Metal with `f32` produce the same 220 tokens; Metal with half floats
    produces the same for seven replies and a different word from the eleventh token of the
    eighth, at a point where the prompt leaves two continuations about equally likely. So
    "the same token at every step" holds on the short prompts of the parity test and not
    always after a long one.
11. **Metal and Vulkan kernels are correct, not fast** (medium; performance work, not gate work).
    `fused_dequant_gemv` uses one thread per output element and decodes the weight row again
    for every token of a prefill batch; f32/f16/bf16 weights are read a byte at a time so an
    unaligned tensor needs no special case; attention recomputes each score in its second
    pass. The Vulkan kernels are simpler still: one invocation per token for the norm and per
    head and token for attention, with plain loops. **Measured 2026-12-11** against llama.cpp
    and profiled: see "After Phase 4: speed". llama.cpp is about 12 times faster on prompts
    and 15 times on decode at a 4,000-token context, and the two kernels named here are where
    the time goes.
12. **`objc2` and `objc2-foundation`, and two features of `objc2-metal`** (low; for the
    record). The plan named the two crates; `block2` and `objc2-core-foundation` came in as
    `objc2-metal` features that the no-copy buffer call and the GPU timestamps need. All MIT.
    cargo-deny has not been run on the new `Cargo.lock`.

13. **AVX-512 is not written** (medium; the owner decides). §7 names it for the CPU backend.
    The plan was to check once whether it can be run here and to defer it if not: Docker's
    x86-64 emulation on this Mac is Rosetta, whose CPU reports AVX2 and FMA but not AVX-512
    (checked 2026-12-11 with `/proc/cpuinfo` in an x86-64 container), so AVX-512 code could not
    be executed, and code that cannot be run is not shipped. On x86-64 the CPU backend uses the
    scalar kernels. Also open from the plan: AVX-512 intrinsics are stable from Rust 1.89, above
    the declared minimum of 1.85. An AVX2 path could be written and run under Rosetta; it is
    not in the specification and was not asked for.
14. **The software Vulkan driver in CI cannot run real models** (low). llvmpipe lets a kernel
    address 128 MiB per buffer (`maxStorageBufferRange`); a matrix larger than that is refused
    when the backend is built, with the device's limit in the message. Splitting a matrix
    across buffers would lift it and is not done. MoltenVK has no such limit in practice.
15. **`ash`, `gpu-allocator` and what they bring** (low; for the record). Both are in §2's
    list. They add `libloading` (ISC), `presser` and `log` to `Cargo.lock`; cargo-deny passes
    their licences and sources.
16. **Homebrew removed `openssl@4` from this Mac** (owner decides; see `docs/OPS_LOG.md`,
    2026-12-10 23:48). A side effect of `brew install molten-vk vulkan-loader`: Homebrew ran
    its periodic cleanup and uninstalled `openssl@4` as an unused dependency. Nothing in the
    Homebrew, cargo or `/usr/local` binaries links to it. To put it back: `brew install
    openssl@4`.

22. **Qwen4 as the test model** (owner, 2026-12-11: "let use the latest QWEB 4 model for
    testing etc"; the owner decides how). Qwen4-35B-A3B is on the external drive already, no
    download needed: `/Volumes/ARGUS5/AIPROJECTS/LLMario-models/qwen4-35b-a3b-gguf-ud-q4_k_xl/`
    (Unsloth UD-Q4_K_XL, two GGUF parts, 36.2 GB). **vortex-engine cannot load it today**, and
    says so (`vortex bench` on it: "split sets are not read yet"). Read from the file's header
    2026-12-11, what stands between the engine and this model:
    - a split GGUF set (the loader reads one file);
    - `general.architecture = qwen4exp`; `engine-core/src/arch.rs` accepts `llama` and
      `qwen2`. It is not a plain transformer: 41 layers, recurrent (`ssm_*`) layers with full
      attention every fourth layer, 256 experts of which 8 are used plus a shared expert,
      hyper-connections (`hc_*`), an attention indexer (`indexer.*`, top 2,048), hashed n-gram
      per-layer embeddings (`ple_*`, a 160-million-row table), key and query norms, and a
      next-token-prediction head (`nextn.*`);
    - tensor formats Q5_K and IQ4_NL, which the decoder and the kernels do not have;
    - a Jinja chat template (11 KB); the server has two built-in templates;
    - no backend runs experts at all yet (the loader only indexes their slices).
    Homebrew's llama.cpp 0.5.0 has `qwen4exp` in its library (not run by this work), and a
    build 13132 is on the drive, so llama.cpp can serve as the reference for it. Not loaded
    here: 36 GB on a Mac with about 32 GB free would have pushed other programs into swap.
    The kernel work in "After Phase 4: speed" carries over (Qwen4 still multiplies matrices
    and attends); support for the architecture is a project of its own, larger than a phase.
    **Started 2026-12-12** (owner: "Start Qwen4 support"), written from llama.cpp b13132's
    `src/models/qwen4exp.cpp` and the file's header. **Rewritten 2026-12-13** (owner: "Yes,
    rewrite it") around shared building blocks, Qwen4 first, in nine stages:
    [MODEL_SUPPORT_PLAN.md](MODEL_SUPPORT_PLAN.md). No engine code changed yet; stage 1
    (split sets, Q5_K and IQ4_NL, the `qwen4exp` configuration) waits for the owner's approval.

23. **The same bits whatever else is in the batch, or a faster prefill** (medium; found
    2026-12-11 in speed step 2; the owner decides). The Metal backend guarantees that a
    token's logits do not depend, in any bit, on the other rows of its batch
    (`several_decode_rows_of_one_sequence`, `crates/engine-backend/tests/common/parity.rs`),
    so that a request's output does not change with what else the server is doing. Keeping
    that across two matrix kernels means both spell out their order of summation
    (`shaders/metal/dequant.metal`). A tile kernel on Metal's SIMD-group matrices measured
    45 ms a 512-token prefill pass against 69 ms for the spelt-out one, but Metal does not
    document the order it adds in, so the small-batch kernel cannot be made to match it.
    Choices: (a) keep the guarantee, as committed; (b) give it up on Metal (a token's logits
    would then differ in the last bits with the size of its batch, as they do in llama.cpp)
    and take the faster tile kernel: by the profile above the eight prefill passes of a
    4,000-token prompt would take about 0.96 s of GPU time in place of 1.15 s (not
    benchmarked end to end); (c) keep it and look for a
    faster spelt-out kernel. The first form is kept in no file: it is in this session's
    history only, and is short to write again from the description under steps 2 and 3.

## How Phase 2 reads the specification where it is silent

- **Watermarks.** At the critical mark, RAM copies of blocks already on NVMe are dropped at once.
  The cache has no notion of priority, so it does not preempt: `MaintainReport::preempt_needed`
  tells the scheduler to, when tier 0 is critical and holds nothing evictable or on its way out.
  The NVMe tier has no watermark; a block there is deleted only when its slot is needed, and a
  block in RAM gives up its mirror before any block that lives only on NVMe is deleted.
- **Getting a slot never waits for the disk.** `append` uses only steps that finish at once (a
  free slot, a copy down to tier 1, dropping a mirrored RAM copy, deleting a block when there is
  no lower tier). With an NVMe tier, cached blocks that are not yet on NVMe are not thrown away
  to make room: `append` returns `KvExhausted` and the scheduler retries after `maintain` and
  `poll_io`. The scheduler must therefore call `maintain` every iteration.
- **Sealing.** A block is hashed and indexed when its last token is committed. If an equal block
  exists it is shared and the new copy freed. This assumes equal prefixes give equal KV bytes,
  which holds within one hash domain (model, KV dtype, LoRA, salt).
- **Batch rows.** Prefill rows first, then decode rows of one token; a row's tokens are adjacent
  with consecutive positions; `block_table_offsets` has one more entry than there are rows.

## Known limits of Phase 2 (by design, each an explicit error or documented, none silent)

- `kv_cache.bin` is scratch: emptied when opened, deleted when the cache is dropped. Nothing
  survives a restart. Blocks on NVMe carry no checksum.
- unix only (`compile_error!` elsewhere): Direct I/O is written for `O_DIRECT` and `F_NOCACHE`.
- Copies between tier 0 and tier 1 are synchronous. Tier 1 is `mlock`ed only when
  `KvConfig::pin_tier1` is set, and a failed `mlock` is an error.
- The SPSC ring has not been run under Miri or ThreadSanitizer (no nightly toolchain installed).
- The Direct I/O timing is a program run by hand, not an assertion in CI.
- Both CI legs run on arm64.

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

17. **A doc link in Phase 1 fails the whole-workspace doc build** (low; found 2026-12-11).
    `crates/engine-weights/src/dtype.rs:13` links to the private item `TABLE`, so
    `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps` over the whole workspace fails there. The
    doc build is not part of CI and was run per crate before, which is why it was not seen.
    One word to fix; left alone because it is outside Phase 4.
18. **`futures-core` is a direct dependency beyond the two crates the Phase 4 approval
    named** (owner may veto). It was already in the lock file through axum and adds no
    package. Without it the server could not name the `Stream` trait its streaming reply
    implements.

19. **Speed, as first seen through `vortex bench`** (medium; performance work nobody has
    asked for yet; the owner's goal is an engine that is world-class on memory and CPU).
    Qwen2.5-0.5B, 4,279 prompt tokens computed, on a Mac that was busy with other work, so
    the numbers are rough: Metal about 820 prompt tokens/s and 8 sequences decoding at about
    145 tokens/s together; the CPU backend about 32 prompt tokens/s and 1.5 tokens/s over the
    whole run. The CPU backend is the numerical reference of Phase 3: it computes on one
    thread. Finding 11 says the same of the GPU kernels. Nothing in Phase 4 changes either.

20. **Debug builds now optimize `engine-backend`** (owner may veto; one stanza in
    `Cargo.toml`). Every debug test that computes now runs the optimized kernels, the Phase 3
    parity tests included. Floating-point results do not depend on the optimization level in
    Rust, and all of them still pass; the release-build tests in CI are unchanged. Removing
    the stanza puts everything back and makes the CPU gate test take about 2.5 minutes.

21. **Mesa 22.3's llvmpipe ends shader loops after 65,535 rounds** (medium; found 2026-12-11
    by Gate 4 on Linux; the silent wrong result is fixed, the limit itself is the driver's).
    **Since ef35195 the limit is no longer on the context.** The attention kernel walks 64
    positions an invocation, so on that driver a context is right up to about 3.3 million
    tokens by the count of loop rounds (51,720 segments; by calculation only, the longest
    one run there is 1,400 tokens, within 3.3e-6 of the CPU reference, where 1,235 was the
    limit before). What the driver's limit now bounds is the width of a matrix: rows of up
    to 22,272 columns are right (tested) and of 22,336 are refused when the backend is
    built, with the count in the error (tested). No supported model comes near (the widest
    row here is 4,864). Gate 4's Vulkan test still runs on MoltenVK only: it was not tried
    on Mesa again. Not verified: whether a newer Mesa has the limit (the self-test measures
    it, so nothing needs changing if it does not), and whether any vendor driver has one.
24. **KV block copies on Vulkan have no barrier of their own** (low; found 2026-12-11 by the
    reviews of ef35195; predates it; nothing was observed to go wrong; not changed because
    it is outside what was asked). `crates/engine-backend/src/vulkan/pool.rs`: a download
    is a command buffer with one copy, a fence wait, and then a host read of the staging
    buffer (`finish`, about line 165) with no barrier to the host stage, which the Vulkan
    specification asks for (ef35195 added that barrier to batches, not here). And two block
    copies submitted to one queue without waiting for the first (the trait's
    `copy_kv_block_async` then `read_kv_block_async` on one slot) have no barrier between
    them; `VulkanKvStore` waits for each, so the cache is not affected, and whether any
    other caller does this is unverified. The fix would be one barrier after the copy in
    `submit` (source the transfer stage and its writes; destination the transfer and host
    stages, their reads and writes and host reads), valid on a transfer-only queue. Owner
    decides whether to make it.
25. **Nothing here checks what the Vulkan driver was given** (low to medium; 2026-12-11).
    MoltenVK and llvmpipe run a batch's commands one after another, so a missing or
    misplaced barrier cannot show in results on either, and the tests check the engine's
    own record of its commands (see "Step 5"). The independent check is the Khronos
    validation layer with synchronization validation, which is not in the CI image or on
    this Mac; adding it is a download (Debian's `vulkan-validationlayers`; on the Mac,
    Homebrew's `vulkan-validationlayers`), so it waits for the owner. With finding 8 (no
    vendor GPU driver has run this backend) it is the main unproven part of the Vulkan
    backend: a desktop driver may really run two dispatches at once.

26. **Two server tests fail about one run in twenty on Linux** (medium for the local CI, which
    they make fail by chance; found 2026-12-12 while following up the CI failure of step 6;
    **present before step 6**: 10 of 200 runs on a clean export of 8a850e5, 3 of 100 at
    d73836f; never seen on macOS). `crates/engine-server/tests/http.rs`:
    `models_health_and_metrics` (lines 319 and 321) reads `/metrics` right after a reply
    ends, and the engine publishes its counters after it has delivered the reply
    (`engine-scheduler/src/engine.rs`, `complete` then `publish`), so the page can be one
    request short; `seeds_stop_strings_and_the_end_of_a_turn` (line 181) requires the engine
    to have computed fewer than all 48 tokens when a stop string cancelled the request, which
    holds only if the server's thread is quicker than the tiny model's remaining tokens. Both
    are the tests' assumptions about timing, not wrong results. Not changed (outside what
    was asked). A fix would be: the metrics test waits, with a limit, for the counters to
    reach their values; the stop test compares against a longer reply so that the engine
    cannot finish first. Until then a failing Linux leg with one of these two lines is this
    finding; run the leg again and record both runs. Owner decides.

    **Fixed in the tests, 2026-12-12** (owner: "Yes, fix them"). Checked before changing:
    the metrics test had **two** causes, not one. (a) Lines 319 and 320 (`completed`,
    `submitted`): `Control::serve` calls `scheduler.complete`, which sends the reply's final
    event, and only then `publish`. (b) Line 321 (`time_to_first_token_seconds_count`, 2
    instead of 3): the three "Hello" requests were sampled (temperature 1.0, no seed), and
    when the first sampled token is an end-of-sequence token, `Scheduler::emit` ends the
    request without a token event, so `Pump` never records a first token. The stop test's
    `completion_tokens` is the engine's own count (`Scheduler::finish`), and the server
    cancels only after it has decoded the tokens up to the stop string (`Pump::next`).
    The changes: the metrics test asks for greedy replies, requires each to have tokens, and
    waits (up to 30 s) until the engine's published `completed` is 3 and nothing is live
    before it reads `/metrics`. The stop test keeps its checks of the text and the finish
    reason and drops "fewer than 48 tokens". The new test `a_stop_string_stops_the_engine`
    makes that claim on a long-context server against a greedy reply of `LONG_REPLY` (4500)
    tokens, which takes about a second, so the engine cannot finish first. No source file
    changed. Proved by: `cargo test -p engine-server --test http` 11 passed; with the
    cancel in `Pump::next` commented out, the new test fails (`completion_tokens` 4500) and
    the old one still passes; the `http` tests 100 times on macOS, 0 failed; 500 times on
    Linux in `vortex-ci-vulkan:1.100.1` (8 CPUs), with **0 failures of these two tests**
    (before: 10 of 200). `cargo fmt --check`, clippy clean, `cargo test --workspace` 319
    passed, 0 failed, 34 ignored.

27. **`a_full_queue_answers_429` failed once in 500 Linux runs** (low; found 2026-12-12
    while checking the fix for finding 26; run 29 of the first 200; not reproduced in the
    next 300; never seen before in the saved logs). It failed at its first assertion
    (`crates/engine-server/tests/http.rs:667`, at least 3 accepted and at least 1
    refused); the message with the counts was not kept by my script. **Cause not
    confirmed.** My hypothesis, from the code only: a 200 means the request entered the
    engine's one-place channel (`EngineHandle::submit`, `try_send`), not that the control
    thread has taken it, so if that thread does not drain the second request before the
    other six arrive, only two are accepted. A fix would be for the test to wait, after
    each of the first two accepted requests, until the engine has taken it. Not changed
    (outside what was asked). Owner decides.

    **Fixed in the test, 2026-12-12** (owner: "Yes, fix it"). The mechanism was confirmed
    by forcing it: with a temporary 200 ms pause in `Control::take_requests` while a
    request runs, the old test failed at the same line with "2 accepted, 6 refused"
    (`engine.rs` restored by `git checkout`). The test now waits (up to 30 s) after each of
    the first two accepted requests until the engine's published `submitted` counts it, and
    then requires exactly 3 accepted and 5 refused (it allowed 3 or 4 before); the first
    reply runs for about a second, so no place frees while the requests are sent. Proved by:
    the test passes, and passes with the forced pause; the `http` tests 100 times on macOS,
    0 failed; 500 times on Linux in `vortex-ci-vulkan:1.100.1`, 0 failed (the Linux binary
    checked to hold the new code); `cargo fmt --check`, clippy clean, `cargo test
    --workspace` 319 passed, 0 failed, 34 ignored.

## Next steps, in order (as of 2026-12-12; superseded by "Start here" §4)

1. Done 2026-12-11 06:25 PST: Phase 3 pushed to the branch on origin (56f5cbe). The record
   commit after it is local and goes out with the next approved push.
2. Owner: whether Gate 3 is passed (findings 8, 10, 13), and findings 1, 2, 4, 7, 16; whether
   and when this branch goes to `main`.
3. Done 2026-12-11 10:49 PST: Phase 4 pushed to the branch on origin (f3fd0d0). The record
   commit after it is local and goes out with the next approved push. Any later commit to
   `vortex-engine/` needs both CI scripts on the new head before it is pushed.
4. Owner: the Phase 4 decisions listed in findings 18, 20 and 21, and whether Gate 4 is
   called passed with Vulkan proven on MoltenVK only.
5. **The speed plan** ("After Phase 4: speed") is done: steps 1 to 6 (Metal: 3e901a8,
   2ace16f, 9e15322, e2a9a82; Vulkan: ef35195; CPU threads: 1def7c9). Decode on Metal is at
   286 tokens a second against llama.cpp's 330; on Vulkan through MoltenVK about 135 to 150
   and on the CPU about 90 on the short benchmark of "Step 5" and "Step 6". Left, each the
   owner's call and none started: "What is left on Metal"; "What is left on the CPU";
   finding 23; findings 24 and 25 (26 and 27 are fixed); `scripts/bench-llamacpp.py` again for the CPU; then Qwen4
   support (finding 22), by the owner's choice after the speed work. After each step:
   `cargo test --workspace`, the Metal and Vulkan parity tests on MoltenVK and on Mesa, the
   mutation check for the changed code, and the benchmarks again on a free machine (check
   with a scaling test first: slow runs on a busy machine look like a defect).
   Done 2026-12-12 17:34 PST: everything up to 39a2121 pushed to the branch on origin.
   Before any later push: both CI scripts on the new head, then one push proposal.
6. If asked for: an AVX2 or AVX-512 path (finding 13); matrices split across buffers for
   small-limit Vulkan drivers (finding 14).

## How to resume: the full command list (Phases 1-4; for current use see "Start here" §6, and use `cargo +1.100.1 clippy`)

```bash
# Build output goes to the external build image; attach it first (see docs/OPS_LOG.md).
diskutil image attach --nobrowse "/Volumes/ARGUS5/AIPROJECTS/LLMarioBuild.sparsebundle"
cd vortex-engine    # `target` is a link into the image; it is not in git, recreate it in a new checkout
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
# Before any push: the same on the exact commit, macOS and Linux.
VORTEX_CI_CACHE=/Volumes/LLMarioBuild/vortex-ci scripts/ci-local.sh

# Phase 2 extras
cargo test -p engine-kv -- --ignored          # the io_uring tests; Linux where io_uring is allowed
# The same in Docker, from the repository root. It switches the container's seccomp profile off
# (a security setting: ask the owner first); no network, the container removes itself.
git archive <commit> vortex-engine | docker run --rm -i --network none \
  --security-opt seccomp=unconfined \
  -v llmario-ci-cargo-home-cache:/cargo-home -v vortex-ci-linux-target-cache:/target \
  -e CARGO_HOME=/cargo-home -e CARGO_TARGET_DIR=/target llmario-ci-rust:<rust version> \
  bash -eo pipefail -c 'mkdir -p /src && tar -xm -C /src && cd /src/vortex-engine \
    && cargo test -p engine-kv --locked --offline -- --ignored'
scripts/mutation-check.py                     # about 20 minutes (1 to 17: 5); the tree must be clean afterwards
cargo deny --manifest-path Cargo.toml --config ../deny.toml check advisories licenses bans sources
cargo run --release -p engine-kv --example spill_bench -- --dir <a directory on the drive to measure>
# Phase 3: Vulkan (device tests are #[ignore]d; they need a Vulkan 1.3 device)
scripts/build-shaders.sh --check                             # needs Docker and the image below
export VORTEX_VULKAN_LOADER=/opt/homebrew/lib/libvulkan.dylib    # MoltenVK on a Mac (brew install molten-vk vulkan-loader)
cargo test -p engine-backend --lib vulkan -- --ignored --test-threads=1
cargo test -p engine-backend --test vulkan_parity -- --ignored --test-threads=1 --nocapture
#   (commands_that_share_a_buffer_are_ordered_and_no_others prints each batch's barrier count)
cargo test -p engine-backend --test zero_alloc -- --ignored
# The same three on Mesa's software driver, working tree mounted read-only:
docker run --rm -v "$PWD:/src/vortex-engine:ro" -w /src/vortex-engine \
    -v llmario-ci-cargo-home-cache:/cargo-home -v vortex-ci-linux-target-cache:/target \
    -e CARGO_HOME=/cargo-home -e CARGO_TARGET_DIR=/target -e XDG_RUNTIME_DIR=/tmp \
    vortex-ci-vulkan:1.100.1 cargo test -p engine-backend --locked --test vulkan_parity -- --ignored --test-threads=1
# Phase 3 extras
cargo test --release -p engine-backend --test zero_alloc     # the Metal count is asserted in release
VORTEX_TEST_MODEL=<file.gguf> cargo test --release -p engine-backend \
    --test real_model_parity -- --ignored --nocapture [metal|vulkan]   # a backend against CPU on a real file
cargo build --release -p engine-backend --example real_model
scripts/compare-llamacpp.py --model <file.gguf> --kv f32 [--backend metal|vulkan]   # needs llama-server; see its header
# Speed against llama.cpp (starts and stops both servers itself; check the machine is free first)
cargo build --release -p engine-cli
scripts/bench-llamacpp.py --model <file.gguf> --tokenizer <tokenizer.json> --backends gpu,cpu \
  --repeats 3 --vortex-arg=--kv-memory-mb --vortex-arg=432 --logs <dir> --out <results.json>
# Phase 4
cargo test -p engine-scheduler -p engine-server -p engine-cli
cargo test -p engine-scheduler --test launch --test devices -- --ignored   # Vulkan; needs the loader variable above
cargo test -p engine-server --test gate4                    # Gate 4 on the CPU and on Metal
cargo test -p engine-server --test gate4 -- --ignored       # Gate 4 on Vulkan (MoltenVK; not Mesa 22's llvmpipe)
scripts/mutation-check.py [numbers]                         # 361 in all (2026-12-15); those tagged "glsl" (Vulkan kernels) need Docker
scripts/mutation-check.py $(seq 166 214)                    # the Vulkan barrier ones; about 20 minutes; edit no source meanwhile
scripts/mutation-check.py $(seq 18 27) $(seq 215 235)       # the CPU backend and its threads; about 15 minutes
target/release/vortex bench --backend cpu [--threads N] ...  # the CPU backend; without --threads, the performance cores
cargo build --release -p engine-cli            # the binary is target/release/vortex
M=/Volumes/ARGUS5/AIPROJECTS/vortex-models
target/release/vortex bench --model $M/qwen2.5-0.5b-instruct-q4_k_m.gguf \
    --tokenizer $M/qwen2.5-0.5b-instruct-tokenizer/tokenizer.json \
    --context 8192 --requests 8 --concurrency 8 --max-tokens 160 --system-tokens 4000 [--speculate] [--json]
# Starts a server (a port: ask the owner first unless it is --port 0 for a short check). Ctrl-C stops it.
target/release/vortex serve --model $M/qwen2.5-0.5b-instruct-q4_k_m.gguf \
    --tokenizer $M/qwen2.5-0.5b-instruct-tokenizer/tokenizer.json --port 0
```

The image `vortex-ci-vulkan:1.100.1` is local, not in a registry. To rebuild it:
`docker build -t vortex-ci-vulkan:1.100.1 -` with a Dockerfile of two lines on standard input:
`FROM llmario-ci-rust:1.100.1` and `RUN apt-get update && apt-get install -y
--no-install-recommends mesa-vulkan-drivers libvulkan1 vulkan-tools glslang-tools spirv-tools`
(the base image is the one `scripts/ci-local.sh` builds). The committed SPIR-V was written by
glslang 12.0.0, which is what Debian 12 installs; another version produces other bytes, and
`build-shaders.sh --check` says so.

Inputs: the tests need none outside the repository; every model and tokenizer file they use is
generated in a temporary directory. The two by-hand checks on real files used (not in the
repository, and not needed by CI): SmolLM2-1.7B-Instruct Q4_K_M, a file that was already on the
external drive, and `qwen2.5-0.5b-instruct-q4_k_m.gguf` from Hugging Face
`Qwen/Qwen2.5-0.5B-Instruct-GGUF` (491,400,032 bytes, SHA-256
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`), kept in `vortex-models/`
under the external drive's downloads folder. Any GGUF of a dense Llama or Qwen2 model in the
eight supported formats will do.
