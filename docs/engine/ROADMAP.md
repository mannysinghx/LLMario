# Engine roadmap: evaluation and what to build next

**Status:** proposed · **Date:** 2026-12-09 · **Scope:** the native engine, the supervisor's memory
and speed planning, and the benchmark suite. No code changed with this document.

This is an evaluation of where LLMario stands against one goal, the fastest and most
resource-efficient local engine for open models on 8, 16 and 32 GB machines, and the order of work
that follows from it. It was written in answer to a brief that assumed LLMario only orchestrates
llama.cpp and MLX. That is no longer true: the repository has its own Rust engine
(`crates/engine/*`, off by default behind `[backends.native] enabled`) with a no-allocation memory
planner, paged and 8-bit KV, an SSD KV tier, MoE expert streaming, a Metal backend and pressure
relief. Most of what such a brief would call the long-term moat is built or designed in
[ARCHITECTURE.md](ARCHITECTURE.md). This roadmap is the remaining delta.

**Evidence.** Every measured number comes from [STATUS.md](STATUS.md),
[PHASES_16GB_AND_SPEED.md](../PHASES_16GB_AND_SPEED.md) and `benchmarks/results/`, all on one Apple
M4 Max with 64 GB. No benchmark was run for this document. Figures marked "cited" are external
numbers quoted in ARCHITECTURE.md. Statements about what the code does or lacks were checked against
the tree at commit fa504c5.

## 1. Bottleneck audit

| # | Gap | Evidence | Why it matters |
|---|---|---|---|
| 1 | No run on a real 8 or 16 GB machine | Every small-machine result is a plan or a simulation on the 64 GB Mac | The 16 GB goal is unverified; `--memory-limit` does not reproduce the GPU working-set cap or real memory pressure |
| 2 | The engine is off by default and runs on macOS and Linux only | Windows and NVIDIA run llama.cpp, with offload "implemented-unvalidated" in `docs/support-matrix.toml`; Vulkan (M6) not started; the AVX2 kernels have never been timed | The differentiating features reach no Windows user |
| 3 | Plans use installed memory, not free memory | Gemma 4 12B on a memory-short desktop read 13 GiB from disk to answer one question (23 s); this is now reported (`paging`, the plan note) but nothing acts on it | The remaining "freeze" case |
| 4 | Streamed MoE plans run on the CPU only | Metal refuses a plan that streams experts (no GPU expert cache) | A 30B-A3B on 16 GB gets CPU speed |
| 5 | Hybrid and window caches cannot be rewound | No turn-end checkpoints; Qwen3.5 and Gemma 4 reuse a prefix only when the whole saved state is a prefix of the prompt | These are the best 16 GB models, and an edit or a regeneration recomputes the prompt |
| 6 | No speculative decoding in the engine | Only through llama.cpp flags (MTP +11–19 %); `crates/engine` has no draft or n-gram code | Turning the engine on gives that gain up |
| 7 | Prompts are slower than llama.cpp | Metal 0.77–0.96× (0.77 on Qwen3.5-0.8B, 0.88–0.96 on the other dense and hybrid models, about 0.85 on the MoE); CPU at 4K tokens 0.69× | Time to first token on long first prompts |
| 8 | CPU decode is at about 0.42× of the CPU roofline | 109–113 tok/s against roughly 264 (290 GB/s ÷ 1.1 GB per token); about 5 ms per token is outside the matrix products | The design target is 0.6× |
| 9 | Tuning is static | `llmario-engine probe` reports capabilities only; bandwidth is a published table; one thread count serves prompts and decode (7–9 % of prompt speed unused) | Predictions below 1B are 36 % off and base chips are uncalibrated |
| 10 | The gateway sizes prompts as characters ÷ 4 | [validate.rs:307](../../crates/api/src/validate.rs): 2,581 estimated against 4,213 real tokens | Breaks "measured ≤ planned" |
| 11 | The scheduler crate is not wired in | No crate depends on `llmario-engine-sched`; the server runs its own batching loop | No priorities or retraction between app and API traffic |
| 12 | Pressure relief exists only in the engine | llama.cpp and MLX engines never give memory back | Behaviour differs by backend |

"Fit or refuse" is mostly solved for the engine: the ladder drops caches, then slots, then KV
precision, then context, then streams experts, and only then refuses. A dense model larger than
memory is still refused, and that is correct (see the verdicts below).

## 2. Architecture

`✓` is built, `✗` is a gap this roadmap closes.

```
 clients ─► Gateway (OpenAI API, limits, monitor)                     crates/api
              ▼
        Supervisor: byte-based admission, LRU, pressure policy        crates/supervisor
              │  ▲ plan / ledger / stats / paging
              ▼  │
 ┌─────────────── llmario-engine (one process per model) ────────────────────────┐
 │ [1] Hardware Profiler   capability probe ✓                                    │
 │                         30 s microbench: RAM GB/s per compute unit, GEMV/GEMM,│
 │                         attention at 3 KV lengths, SSD sequential and         │
 │                         expert-sized reads ✗  → autotune cache                │
 │        ▼                                                                      │
 │ [2] Planner + Ledger ✓  no-allocation plan; ladder: caches → slots → KV q8 →  │
 │                         context → stream experts → refuse; plan vs free RAM ✗ │
 │        ▼                                                                      │
 │ [3] Slicer / Placement  tensor group → {compute unit, residency}              │
 │       dense, attention, router: resident on the fastest unit ✓                │
 │       routed experts: resident share ✓ · page cache + SSD ✓ · GPU cache ✗     │
 │       dense spill to host RAM or a remote Device ✗                            │
 │        ▼                                  ▼                                   │
 │ [4] Weight Streamer ✓          [5] KV Manager                                 │
 │   zero-copy mmap, read-ahead,    paged 32-token blocks ✓  q8_0 ✓              │
 │   reads issued right after       hashed prefix blocks ✓   SSD tier ✓          │
 │   routing (F_RDADVISE)           pressure relief ✓  checkpoints ✗  RAM tier ✗ │
 │        └───────────────┬──────────────────┘                                   │
 │                        ▼                                                      │
 │ [6] Step Scheduler   decode-first token budget ✓  continuous batching ✓       │
 │                      priorities / retraction ✗  acceptance-gated speculation ✗│
 │                        ▼                                                      │
 │ [7] Backends  CPU NEON ✓ AVX2 (untimed) · Metal ✓ · Vulkan ✗ · NPU ✗ · Remote ✗│
 └───────────────────────────────────────────────────────────────────────────────┘
 Fallback engines under the same supervisor: llama.cpp (Windows, NVIDIA, MTP today), MLX
```

### Verdicts on the techniques considered

| Technique | Verdict | Basis |
|---|---|---|
| Dense weights streamed from NVMe | Do not build | A dense model rereads all its weights for every token; the 13 GiB-per-answer incident in the audit is what it looks like |
| MoE expert slicing | Invest further | Built on the CPU: at 25 % of experts resident, 12–13 tok/s with early reads against 5.4–5.8 by page faults (simulated cache) |
| Pinning "hot" experts | Do not build on unified memory | The page cache's LRU order read 373 MB per token; pinning experts profiled on another prompt read 486 MB |
| GPU/RAM layer split | Validate; expect little on Macs | gpt-oss-20b split ran at 61–71 tok/s against 105.6 all on the GPU; it is the main lever on discrete GPUs |
| Requantizing at load | Do not build | Costs load time and breaks page-cache sharing; choose among published variants instead (the 3-bit tier is in the catalog) |
| Pruning, slimming, early exit | Do not build | Needs per-model retraining; LayerSkip is CC-BY-NC, which the licence policy excludes |
| 8-bit KV, paging, SSD offload | Done | q8_0 has 30 of 30 parity comparisons; a 4,374-token conversation is read back in 0.08–0.38 s against 1.6–52 s recomputed |
| 4-bit keys, score-based eviction, token compression | Never automatic | 4-bit keys collapse some models (cited); the design already rejects eviction schemes |
| Direct I/O, `F_NOCACHE`, DirectStorage | Discrete GPUs only | On unified memory it defeats the zero-copy mapping Metal uses |
| Apple Neural Engine, closed NPU runtimes | Out by policy | Open-source-only rule; an Intel OpenVINO delegate is the one allowed path |
| Draft-model speculation | Off | −23 to −47 % on llama.cpp; MLX gained 17–46 % but one answer changed |
| N-gram speculation | Only behind an acceptance gate | +225 % on quoting, −10 % elsewhere |
| Multi-machine pooling | A capacity feature, last | Adds memory, not speed; the engines' cluster traffic is unauthenticated today ([MULTI_MACHINE.md](../MULTI_MACHINE.md)) |

## 3. Roadmap

### Phase 1: quick wins (weeks; mostly finishing and proving what exists)

1. Get a 16 GB base M-series Mac, and an 8 GB one, and run `benchmarks/reference-16gb.toml` on
   them. This gates every change of default.
2. Count prompt tokens with the model's tokenizer in the gateway (gap 10).
3. Plan against the memory available now, and act on `model_does_not_fit_memory`: tell the user and
   offer a shorter context or a smaller variant (gap 3).
4. Separate thread counts for prompts (all cores) and decode (performance cores) (gap 9).
5. The supervisor unloads idle llama.cpp and MLX engines on a pressure warning (gap 12).
6. Profiler v0: a 10-second streaming-read and SSD-read probe that replaces the published
   bandwidth table.
7. KV disk tier: "Clear history" clears it, and files get a maximum age (already an open finding
   in [PROGRESS.md](../PROGRESS.md)).
8. A benchmark job in `scripts/ci-local.sh` (section 4).

### Phase 2: resource and memory engine

1. Turn-end checkpoints and a RAM tier for recurrent and window caches (gap 5; ARCHITECTURE §8.6).
2. Speculation in the engine: n-gram lookup that turns itself off at low acceptance, MTP heads with
   few-row GEMM kernels, and a greedy-equivalence test (gap 6; milestone M8 pulled forward).
3. A GPU expert cache so streamed MoE plans run on Metal (gap 4).
4. The full auto-tuner: a kernel choice per operation and a measured efficiency per device
   (ARCHITECTURE §7.8).
5. Kernel work where the measured gaps are: the 5 ms of CPU time per token outside the matrix
   products, CPU prompts (SME2 on M4 and later, the repack cache), Metal flash kernels for window
   layers, a chunked DeltaNet scan (gaps 7 and 8).
6. Wire in the scheduler crate, or delete it (gap 11).
7. Thermal and battery profiles (the engine has none today).
8. Make the engine the default on Apple silicon for the families with parity (gap 2).

### Phase 3: what others cannot copy quickly

1. The Vulkan backend and a Windows port of the engine (job objects, DXGI budget, spill detection),
   with dense-layer spill and a hot-expert GPU cache. Needs an NVIDIA or AMD machine, which the
   project does not have.
2. Multi-machine through the `Device` / `Transport` traits: `llmario worker`, a Thunderbolt bridge
   first, pipeline mode for capacity.
3. An OpenVINO NPU delegate for embeddings and draft models.
4. LoRA hot-swap and the safetensors forward path, which removes the dependency on MLX.

## 4. Targets and the regression suite

| Measure | Today (M4 Max) | Target |
|---|---|---|
| Plan bound and tightness | The bound holds; estimate ÷ peak 1.08–1.28 on llama.cpp; 2.84 on the engine at M1, not re-measured since the paged cache | measured ≤ planned always; planned ≤ 1.15 × measured |
| Footprint after load, mapped weights excluded | 75–509 MiB (llama.cpp 800–1,366) | ≤ 0.5 GiB |
| Time to first token, short prompt, Metal | 31 ms (llama.cpp 37 ms) | ≤ llama.cpp + 10 % |
| Time to first token, returning 4K-token conversation | 0.08–0.38 s (plain attention models only) | ≤ 0.5 s, hybrids included |
| Cold load | 0.25–0.36 s per GiB from an external PCIe SSD | ≤ 0.3 s per GiB from internal NVMe |
| Decode against llama.cpp | Metal 0.97×, CPU 0.89–0.96× | Metal ≥ 1.0×, CPU ≥ 1.0×, then 0.6× of the roofline |
| Prompts against llama.cpp | Metal 0.77–0.96×, CPU 0.69× at 4K tokens | Metal ≥ 1.0×, CPU ≥ 0.9× |
| Speculation | +11–19 % (MTP through llama.cpp) | ≥ +15 % in the engine, no regression when off |
| Speed prediction error | ±8 % on the reference set, −36 % below 1B | ±15 % on every tier |
| Paging | Reported only | No swap-ins, and under 1/20 of the weights read per token, on every recommended setup |

| Tier | Largest comfortable model (planned; not measured on real hardware) |
|---|---|
| 8 GB (about 5.3 GB usable) | 4B dense or hybrid at 4-bit |
| 16 GB (about 10.7 GB) | 9–12B dense; 14B with 8-bit KV; a 30B-A3B MoE streamed at ≥ 12 tok/s |
| 32 GB (about 21.3 GB) | The 24–31B class; 35B-A3B at 3-bit |
| Two 16 GB Macs | A 27B at 4-bit (15.8 GiB peak on one machine); no speed target until measured |

**Regression suite.** The parts exist: `llmario bench`, three suites under `benchmarks/suites/`, the
quiet-machine guard, `scripts/engine/bench_cpu.py` (old and new binaries interleaved),
`scripts/engine/bench_pressure.py` and the golden parity tests. To add:

- A benchmark job in `scripts/ci-local.sh` that gates on the ratio between interleaved old and new
  builds, never on absolute speed. The thresholds are the owner's decision; a starting point is
  0.97× for decode and 1.03× for footprint.
- The small Macs as nightly remote targets.
- A trend table across `benchmarks/results/`.
- Quality gates on every change of KV precision or speculation: greedy parity, the fixed question
  set, and a KLD check against the f32 path.

## 5. Trade-offs and risks

- **"Fastest" cannot be won on raw decode speed.** Decode is limited by memory bandwidth and the
  engines already reach 73–90 % of it in this repository's calibration. The claims that can be
  defended are the largest useful model per GB, no freezes, and returning conversations that start
  at once.
- **Quality.** 8-bit KV is near-lossless and 3-bit weights are labelled with their cost. The int8
  CPU kernels flip near-tie tokens against llama.cpp. Every speculation mode must pass greedy
  equivalence before it is a default.
- **No CUDA is a deliberate cost.** Vulkan reaches about 79 % of CUDA's prompt speed and 91 % of its
  decode speed on an RTX 5090 (cited), so on Windows with NVIDIA the engine will stay behind
  llama.cpp's CUDA build on prompts.
- **Maintenance.** Three backends, two GPU APIs to come and new model families every month, all
  validated on one machine. The support matrix must keep claiming only what was measured.
- **Privacy.** KV files on disk are unencrypted and can be turned back into prompts, which matters
  for a privacy-first product.
- **Complexity traps.** The "do not build" rows above, multi-machine pursued for speed, and
  benchmarks taken on a shared machine.
