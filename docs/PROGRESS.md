# Progress

Where the work stands, so any session or person can pick it up. Engine milestones and their
measurements are in [engine/STATUS.md](engine/STATUS.md); side effects outside the working tree
are in [OPS_LOG.md](OPS_LOG.md). What to build next in the engine, and why in that order, is in
[engine/ROADMAP.md](engine/ROADMAP.md).

## Where it stopped (2026-12-09)

- Branch `claude/llmario-eval-architecture-0a102f` (worktree
  `.claude/worktrees/llmario-eval-architecture-0a102f`), on top of fa504c5: 572ebca adds
  [engine/ROADMAP.md](engine/ROADMAP.md); 42e637e updates serde_json to 1.0.157 in `Cargo.lock`
  (owner: "Yes, update and push"); the rest is these lines and the ops log. **Not pushed, not
  merged into `main`**: `scripts/ci-local.sh` still fails its `licenses` job on the branch, now
  on four yanked crate versions (open findings). No source code changed and no benchmark was run.
- Everything else is as it was on 2026-11-23, below.

### Before that (2026-11-23, 21:27 PST)

- **LLMario 0.2.3 is published** (GitHub release v0.2.3, Latest: macOS dmg signed and notarized,
  Windows setup exe and CLI zip, checksums) and `main` holds the version bump and the README/site
  links to it; the site redeploys from that push. Release files are copied to
  `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/0.2.3` (with `notes-0.2.3.md`).
- 0.2.3 adds the runtime monitor: desktop Monitor panel (⌘⇧M), `llmario top`, `GET /llmario/monitor`,
  and the `url`/`cookie` advisory updates.
- Branch `release-0.2.3` (origin at 2bfb759, the tagged commit) is merged into `main`; the owner may
  delete it. The Beta edition (0.3.0-beta.4) does not have the monitor yet.

## Done and verified

| Piece | Proof | Result |
|---|---|---|
| Benchmark driver `scripts/engine/bench_cpu.py`, `bench_pressure.py` | ran on five models | reports under `benchmarks/results/2026-11-16-apple-m4-max-64gb-cpu-shared/` |
| Memory-pressure relief in the engine (`crates/engine/server/src/pressure.rs`, `engine.rs` `relieve` / `shed_idle`) | `LLMARIO_TEST_GGUF=<gguf> cargo test --release -p llmario-engine --test serve_e2e -- --test-threads 1` | 4 of 4 pass on Qwen3-1.7B and Qwen3.5-0.8B; 476 → 127 MiB measured |
| Read-ahead at load, dense models with room in memory (`crates/engine/model/src/stream.rs` `readahead`) | `bench_cpu.py --modes serve`, old and new interleaved | cold load −28 % to −35 % on three models, MoE unchanged |
| Paging detection and availability note (`engine.rs` `account_paging`, `crates/engine/plan` `availability_note`) | `cargo test -p llmario-engine-plan` | 5 pass |
| Headroom taken once; supervisor estimate for the native engine (`crates/supervisor/src/memory.rs`, `crates/adapter_native`) | `cargo test -p llmario-supervisor`; `llmario-engine plan <9B gguf> --memory-limit 6442450944 --memory-headroom 0` | 34 pass; fits (was refused) |
| Engine default threads = performance cores (`default_threads`) | three interleaved `raw-run` rounds | decode 93–100 vs 77–86 tok/s; prompts 246–249 vs 269–273 |
| Security fixes (docs/THREAT_MODEL.md T17–T22) | unit tests in `crates/engine/server` (`guard_tests`), `crates/engine/formats`, `crates/api`, `crates/model_registry`; e2e `browser_requests_are_refused` | pass |
| Local CI, six jobs (Linux and macOS tests, both engine e2e legs, desktop, licenses) | `scripts/ci-local.sh` | PASS on 259ba98 and on the head |
| Whole workspace | `cargo fmt --all --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` | clean; 479 passed, 0 failed |
| Greedy parity with llama.cpp unchanged | `LLMARIO_GOLDEN_DEVICES=cpu LLMARIO_TEST_GGUF=<Qwen3-1.7B> cargo test --release -p llmario-engine --test llama_cpp_golden` | pass (one model; the kernels were not touched) |
| Runtime monitor endpoint, live request phases (incl. `running` for non-streaming), recent ring, fast-poll reuse, busy-sampler fallback (`crates/api/src/monitor.rs`) | `cargo test -p llmario-api` | 20 pass |
| Monitor end to end with a real engine process (mock) | `cargo test -p llmario --test e2e runtime_monitor` | pass |
| Live sampler: CPU from CPU-time deltas, stale-pause reset, lingering pids, GPU tool deadline (`crates/hardware/src/live.rs`) | `cargo test -p llmario-hardware` (sleep-to-zero test ran 3× in a row) | 12 pass |
| `llmario top` views, keys, paging, signals, key scope | `cargo test -p llmario --bin llmario top` | 6 pass |
| Desktop Monitor view logic | `node --test apps/desktop/ui/monitor-view.test.mjs` | 6 pass |
| Multi-agent review of the feature (6 reviewers, 2 skeptics per finding, 44 agents) | Workflow `review-runtime-monitor` | 19 findings: 15 upheld, 3 split, 1 refuted; all 18 fixed in the second commit (none high) |
| Desktop panel at 900 px (floats over the chat) and 1180 px (third column) | browser preview, simulated bridge | no overflow; tooltip shows the platform's shortcut |
| `llmario top` live, Qwen3-1.7B on llama.cpp | `llmario serve --port 11597 --preload qwen3-1.7b-gguf-q4km`, then `llmario top --url http://127.0.0.1:11597` | reading → generating seen, 227 tok/s live, cache reuse and decode tok/s from llama.cpp |
| Whole workspace after the review fixes | `cargo fmt --all --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, `cargo clippy -p llmario-desktop -- -D warnings` | clean; 503 passed, 0 failed |

## In flight / interrupted

Nothing half-done in the tree.

## Open findings and decisions

| Item | Where | Severity | Who decides |
|---|---|---|---|
| The gateway sizes requests by characters / 4: for a code-heavy chat it estimated 2,581 prompt tokens where the engine counted 4,213, so it capped the reply at 1,515 tokens (4,096 − 2,581) and MLX ran past the planned 4K window. Replies can stop early, and memory use can exceed the plan | `crates/api/src/validate.rs:307` `check_limits` (estimate at line 300) | Medium | owner (fix: count with the model's tokenizer, or leave headroom) |
| `cargo deny check advisories` fails on four yanked versions in `Cargo.lock`: serde, serde_core and serde_derive 1.0.229 (1.0.230 is current) and pin-project-lite 0.2.17 (0.2.19 is current); the crates.io index confirms the yanks. `main` has them too. They showed up only after the three serde_json advisories (RUSTSEC-2026-0649, -0650, -0659) were fixed in 42e637e; the earlier run's log does not mention them, and why is not known. Tried on a commit that is on no branch (cf1445b, parent 42e637e, `cargo update -p serde -p serde_core -p serde_derive -p pin-project-lite`, 8 lines of `Cargo.lock`): `scripts/ci-local.sh` passes all six jobs (504 and 483 tests, 4 + 4 engine e2e, 16 desktop, advisories ok) | `Cargo.lock`; logs `.git/ci-local/42e637e….licenses.log`, pass record `.git/ci-local/cf1445b….pass` | Medium (blocks every push under the local-CI rule) | owner: approve the wider lock update (asked 2026-12-09) |
| RUSTSEC-2026-0543: chrono 0.4.45 reported unmaintained (a notice, not a vulnerability; no upgrade available). Excepted in `deny.toml` on 2026-11-17 at the owner's word. Still to decide: whether to move the six workspace crates that use chrono to jiff or time. That alone does not let the exception go, because rmcp 3.10.0 and schemars 1.2.2 depend on chrono too | `deny.toml` `[advisories]`; `Cargo.lock:55` | Low | owner |
| Web tools: the Rule-of-Two gate is not wired into the agent loop, so injected web text can make a model fetch a URL carrying conversation data | `crates/engine/server/src/agent.rs` `run_inner`; gate in `crates/engine/tools/src/policy.rs` | High, only with `web_access = true` (off by default) | owner: fix before promoting web access |
| No per-launch secret between gateway and engine; port chosen before the engine binds it | `crates/supervisor/src/engine.rs` `free_port` | Low (another local user) | owner |
| KV disk tier keeps conversations unencrypted and "Clear history" does not clear it | `crates/engine/server/src/kvtier.rs`; `apps/desktop/ui/app.js` | Medium/Low | owner (product: wire Clear history to the tier, add a maximum age) |
| Chat templates from model files render without a time or size limit | `crates/engine/chat/src/env.rs` | Low | engineering |
| Error responses include local paths and engine log tails for remote authenticated clients | `crates/api/src/chat.rs` | Low | engineering |
| Existing `~/.llmario` keeps mode 0755 (only new homes are 0700) | `crates/core/src/paths.rs` `ensure` | Low | owner (tighten existing homes?) |
| `cargo deny check bans` fails (duplicate crate versions; not part of CI, which checks advisories, licenses and sources) | `deny.toml` | Info | engineering |

## Next steps, in order

0. Runtime monitor: done and on `main`. Open owner questions: Apple GPU temperature/power (needs
   root via `powermetrics`); a config switch to turn `/llmario/monitor` off entirely; a live check
   in the built desktop app and against LLMario's own engine. Open questions for the owner: show Apple GPU temperature/power (needs root via
   `powermetrics`, so not done); a config switch to turn `/llmario/monitor` off entirely.

1. Done: `scripts/ci-local.sh` (first run failed on two things older than this branch, a lint
   new in Rust 1.100 and three advisories against rmcp 3.5.1; both fixed in 259ba98).
2. Owner review, then one push and a PR into `main` (no Railway redeploy: nothing under `website/`).
3. Done in the desktop app on `ui-engine-memory`: `paging` and `memory_pressure` from `/engine/stats`.
   Still open: show them in `llmario ps` and `/metrics`; call `/engine/control` `sleep` for idle engines.
4. Separate thread counts for prompts (all cores) and decode (performance cores): measured gap
   7–9 % on prompts.
5. Wire the Rule-of-Two gate into the agent loop (first row above).
6. Measure on a real 8 or 16 GB machine and on Linux x86-64 (nothing here was).
7. With the owner's approval: run `cargo update -p serde -p serde_core -p serde_derive -p
   pin-project-lite` on the branch, add the ops-log entry for the push, run `scripts/ci-local.sh`
   on that head, then push the branch and fast-forward `main` (no force; `website/` is untouched,
   so the site does not redeploy).
8. The engine roadmap ([engine/ROADMAP.md](engine/ROADMAP.md) §3) is proposed, not started: its
   Phase 1 begins with step 6 above and includes steps 3–4. Start a phase only when the owner asks.

## How to resume

```bash
mount | grep LLMarioBuild || diskutil image attach --nobrowse /Volumes/ARGUS5/AIPROJECTS/LLMarioBuild.sparsebundle
cd /Volumes/ARGUS5/PROJECTS/LLMario/.claude/worktrees/llmario-performance-optimization-3de13c
cargo build --release && cargo test
# before/after: build main into another folder and pass both binaries
scripts/engine/bench_cpu.py --engine base=<old llmario-engine> --engine new=target/release/llmario-engine \
  --model /Volumes/ARGUS5/AIPROJECTS/LLMario-models/qwen3-1.7b-gguf-q4km/Qwen3-1.7B-Q4_K_M.gguf \
  --modes raw,serve --threads 8,12,16 --rounds 3 --quiet-idle 75 --out <dir>
scripts/engine/bench_pressure.py <gguf> 2800 1 <old llmario-engine> target/release/llmario-engine
```

Inputs: the model files under `/Volumes/ARGUS5/AIPROJECTS/` (`LLMario-models`,
`LLMario-beta-models`, `llmario-engine-moe-home/models`); `llama-bench` from Homebrew llama.cpp
(build 11146) for the comparison column. The "before" binary of this session was built from
7eeafe6 and lives in `target/baseline/` (build image; rebuildable, not in the repository).
