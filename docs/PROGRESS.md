# Progress

Where the work stands, so any session or person can pick it up. Engine milestones and their
measurements are in [engine/STATUS.md](engine/STATUS.md); side effects outside the working tree
are in [OPS_LOG.md](OPS_LOG.md). What to build next in the engine, and why in that order, is in
[engine/ROADMAP.md](engine/ROADMAP.md).

## Where it stopped (2026-12-10)

- **Latest (2026-12-10): thinking control and planner fixes are on `main`.** They were implemented on
  branch `qwen4-thinking-planner` (owner: "Yes, implement"; implementation commit 96bedba), pushed to
  origin at 87b7daf at 06:57 PST ("Yes, push"), and merged into `main` by fast-forward at the owner's
  word ("Yes, merge it into main") after `scripts/ci-local.sh` passed on the commit that carries this
  line. The push record is in OPS_LOG; if `main` does not contain this line, the merge did not happen.
  `main` is now 0c241d8 plus the six documentation and benchmark commits made since (7a99eee, 4aef1cb,
  4bb8455, 64f913e, 48e9b8d, 34826b2), 96bedba, and documentation commits. It does not contain the 0.2.4
  release commits (branch `release-0.2.4`, local only, below): the workspace version on `main` is still
  0.2.3, and `release-0.2.4` now needs rebasing onto `main` before it is built. This worktree
  (`.claude/worktrees/llmario-eval-architecture-0a102f`) is on branch `qwen4-thinking-planner`.
  - Gateway (`crates/api/src/validate.rs`, `chat.rs`): `reasoning_effort`, `enable_thinking` and
    `chat_template_kwargs` are checked and forwarded to every backend instead of being dropped
    (`parse_thinking`, `upstream_body_for`). Every other unknown field is still dropped.
    `llmario run --reasoning-effort <level>` sends the field. Documented in `docs/API.md`.
  - Planner: `llmario model add` / `model refresh` read the tensor index of every shard of a split
    GGUF (`inspect.rs` `shard_tensor_sizes`), so bytes per token and expert sizes are known for split
    files; a new shape field `on_demand_bytes` holds a `per_layer_token_embd` table over 4 GiB, which
    llama.cpp reads from the file when needed; `memory::estimate` leaves it out of the weights for
    llama.cpp only (`resident_weight_bytes`). The hardware report has a new field `memory_pressure`
    (macOS); with it "normal", only the milder "may compress or swap" warning is given, and the
    strong warning now states a risk.
  - Proved by: `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
    `cargo test --workspace` (all passed in the working tree), a live run with Qwen4-35B-A3B in the
    temporary home (results in the benchmark SUMMARY, section "After the fixes"), and
    `scripts/ci-local.sh 96bedba` (PASS: 490 Linux and 511 macOS tests, 4 + 4 engine end-to-end,
    16 desktop, cargo-deny ok). Not checked live: the MLX and native backends (unit tests only), the
    desktop app, Linux and Windows.
  - A model registered before this change keeps its old shape until `llmario model refresh` is run
    (nothing is migrated by itself; the old plan is what it was before).
  - Open, each the owner's decision: `reasoning_effort: "medium"` is refused with HTTP 400 by
    llama.cpp for Qwen4 (its template has low, high, xhigh); the speed formula does not model MTP
    drafting; `model fit` names a largest context it then refuses (overhead grows with context); the
    "available" memory figure on macOS is pessimistic. Details in the SUMMARY.
  - Next, only at the owner's word: the items
    not done here (catalog entry with a minimum build, tool calling / JSON mode on llama.cpp,
    benchmark suites on build 13132 before raising `TESTED_BUILD`, per-model sampling defaults).
  - To repeat the live check: attach the build image, build as below, `LLMARIO_HOME=<temporary home>
    llmario model refresh qwen4-35b-a3b-q4`, `llmario model fit qwen4-35b-a3b-q4`, `llmario serve
    --port <free port>`, then `benchmarks/results/2026-12-10-apple-m4-max-64gb-qwen4-llamacpp-direct/thinking_control.py
    <base url> qwen4-35b-a3b-q4`. The temporary home's `registry.toml` was refreshed in this run; the
    record as it was before is beside it as `registry.before-refresh.toml`.
- `main` is ahead of fa504c5 by the commits of branch `claude/llmario-eval-architecture-0a102f`
  (worktree `.claude/worktrees/llmario-eval-architecture-0a102f`), pushed and fast-forwarded on
  2026-12-09 at the owner's word after `scripts/ci-local.sh` passed on the head:
  - 572ebca adds [engine/ROADMAP.md](engine/ROADMAP.md).
  - 42e637e and 1c36c3e change `Cargo.lock` only: serde_json 1.0.151 → 1.0.157 (RUSTSEC-2026-0649,
    -0650, -0659), and serde, serde_core, serde_derive 1.0.229 → 1.0.230 and pin-project-lite
    0.2.17 → 0.2.19 (the old versions were yanked). Both failed the `licenses` job before.
  - The rest is this document and the ops log.
  No source code changed, no benchmark was run, and the site did not redeploy. Releases 0.2.3 and
  earlier were built with the old lock file. The owner may delete the branch and its worktree.
- Everything else is as it was on 2026-11-23, below.

- After the push (2026-12-09, later the same day): the serde_json exposure of 0.2.3 was checked at the
  owner's request; result in the open-findings table below. That edit to this file is committed on the
  branch only and is **not pushed** (documentation only; a push needs `scripts/ci-local.sh` on the new
  head and the owner's word). The check used scratch copies outside the repo; nothing here changed.

- **Release 0.2.4 is prepared locally and not pushed** (2026-12-09, at the owner's word "Yes, prepare
  0.2.4"). Branch `release-0.2.4` (in this worktree) = `main` (0c241d8) plus: ffea6ba (the finding below),
  70a92b7 (regression test `nested_raw_value_body_is_refused_not_fatal` in `crates/cli/tests/e2e.rs`:
  aborts with the v0.2.3 lock file, passes with the current one), 0afaeba "Version 0.2.4" (`Cargo.toml`,
  `tauri.conf.json`, 28 workspace entries in `Cargo.lock`), and this documentation commit.
  `scripts/ci-local.sh` passed on 0afaeba: 505 macOS and 484 Linux tests, 4 + 4 engine end-to-end,
  16 desktop, cargo-deny ok. Draft notes: `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/0.2.4/notes-0.2.4.md`.
  Still to do, each only at the owner's word: push `release-0.2.4` and start `windows.yml` on it by hand;
  build the signed, notarized dmg with `scripts/release-macos.sh` (this worktree has no `target` link:
  mount `/Volumes/LLMarioBuild` and link it first); then publish as for 0.2.3 (GitHub release with tag at
  0afaeba, download links in `README.md` and `website/index.html`, ops-log entry, fast-forward `main`,
  which redeploys the site). The Beta has the same bug and no fixed build is prepared for it.
- A plan to run Qwen4-35B-A3B through LLMario on this Mac was given to the owner in chat on 2026-12-09
  (llama.cpp route first: a newer llama.cpp beside build 11146, a catalog entry, the n-gram table read
  from disk, planner and gateway changes). First step done 2026-12-09 22:25 PST at the owner's word:
  llama.cpp build 13132 built at `/Volumes/ARGUS5/AIPROJECTS/llama.cpp-b13132` and set as
  `backends.llamacpp.server_path` in `~/.llmario/config.toml` (see OPS_LOG for undo).
  Second step, 22:40 PST: UD-Q4_K_XL downloaded and checksum-verified into
  `/Volumes/ARGUS5/AIPROJECTS/LLMario-models/qwen4-35b-a3b-gguf-ud-q4_k_xl/` (not in the real registry).
  Third step, 2026-12-10 05:25–05:40 PST: **measured on llama.cpp build 13132 directly** (not through
  LLMario), with Docker Desktop quit for the runs at the owner's word and started again after (its
  container `threatclaw-decoy` is back up; see OPS_LOG). Results and method:
  `benchmarks/results/2026-12-10-apple-m4-max-64gb-qwen4-llamacpp-direct/SUMMARY.md`; raw logs in
  `/Volumes/ARGUS5/AIPROJECTS/LLMario-bench/qwen4-35b-a3b-b13132/`. In short:
  - It runs: 70–75 tok/s generation on a quiet machine (67–70 after a 31,013-token prompt), 88–96 tok/s
    with MTP drafting at 2 tokens (one run), prompts read at 910–1,160 tok/s, load in 6–10 s.
  - Memory about 24 GiB (`footprint`, `--load-mode none`), RSS 28–30 GiB after a 31,013-token prompt.
    No swap growth.
  - **The n-gram table stays on disk** with `--load-mode none` and with mapped loading alike, at the
    same speed. So the adapter change proposed earlier (special loading flags for such models) is
    **not needed**. (LLMario passes no `--load-mode` for this model; see the fourth step.)
  - 10 of 33 readings were slow (19–65 tok/s) with either flag set; cause not identified (other
    programs were busy during one of them). Open question, not a finding.
  - `--cache-reuse 256` is refused for this model ("not supported by this context", a warning).
  Fourth step, 06:07–06:17 PST, at the owner's word ("Yes, run it"): **run through LLMario itself**, CLI
  0.2.4 built from this branch, temporary home
  `/Volumes/ARGUS5/AIPROJECTS/LLMario-bench/qwen4-35b-a3b-b13132/llmario-home` (the owner's `~/.llmario`
  untouched). **It works as LLMario is today**: `model add`, `doctor`, `fit`, `serve`, `run`, streaming,
  a second turn, MTP drafting on by itself (1 token); 90 tok/s on short prompts, 78 after 31,005 tokens,
  62 after 103,217 tokens at `--context 131072` (that prompt is read in 183 s); engine resident memory
  about 21 GiB at the default context and about 31 GiB at 103,473 tokens. Gaps, with evidence, in the
  same SUMMARY ("Gaps found"); they are the open findings for this model:
  1. Thinking cannot be switched off or tuned: the gateway drops `chat_template_kwargs` and
     `reasoning_effort` silently (`crates/api/src/validate.rs:278`). Highest impact: short replies are
     eaten by reasoning.
  2. Tool calling and JSON mode are refused on llama.cpp (`unsupported_feature`); LLMario's own engine,
     the only place they exist, has no Qwen4 support.
  3. Planner: memory 38.72/41.30 GiB against about 21/31 GiB, speed "~13 tok/s" against 62–100, a false
     "would be read from storage again for every token" warning, and 1,048,576 context refused.
  4. Smaller: `--cache-reuse 256` has no effect on this model; MTP default of 1 draft token (2 measured
     faster once); quantization shown as `Q4_K_M` for a UD-Q4_K_XL file; no `--mmproj` (no images).
  Not measured: context above 131,072, images, other quantizations, several requests at once, the
  desktop app, answer quality.
  Read from the file's header by `llmario model add` in a temporary home (no load): architecture
  `qwen4exp`, 41 layers of which 1 MTP, 10 attention layers with 2 KV heads × 256, fixed state 63 MiB
  (the engine log shows 63.1 MiB per context checkpoint), context 1,048,576. `llmario model fit` on it
  shows two planner errors, now confirmed by the measurement: weights 33.75 GiB against about 24 GiB
  measured (it counts the 10.7 GiB table as memory, `crates/model_registry/src/manifest.rs:154`), and a
  predicted 13 tok/s against 70–75 measured (it assumes all 33.8 GiB are read per token;
  `bytes_per_token` and `expert_bytes` are not filled in for this file). KV cache as planned: 20 KiB
  per token (2.56 GiB at 131,072; 20 GiB at 1M); not checked against a measurement.
  The adapter turns MTP drafting on by itself when `speculative` is `auto` and the header has MTP
  layers (`crates/core/src/config.rs:238`, `crates/adapter_llamacpp/src/lib.rs:226`); seen working in the
  fourth step.
  Next, each only at the owner's word (nothing below is started): (1) thinking control through the
  gateway for llama.cpp models (pass `chat_template_kwargs` / map `reasoning_effort`), with per-model
  sampling defaults; (2) planner: leave the table's bytes out of planned memory, fill
  `bytes_per_token`/`expert_bytes`, drop the false warning; (3) catalog entry pinned to revision 3260a77
  or later with a minimum llama.cpp build; (4) tool calling and JSON mode for llama.cpp models (pass
  `tools`/`response_format` to llama-server) or Qwen4 in LLMario's own engine: a design decision for the
  owner; (5) the benchmark suites on build 13132 before raising `TESTED_BUILD`.
  To repeat the LLMario run: attach the build image, `CARGO_TARGET_DIR=/Volumes/LLMarioBuild/llmario-eval-architecture-0a102f/target
  cargo build --release --locked -p llmario`, set `LLMARIO_HOME` to the temporary home above, then
  `llmario serve --port <free port> [--context 131072]`; the request scripts (`gateway_tests.py <base url> <model id>` and
  `gateway_prompts.py <base url> <model id> <corpus> think|<sizes>`) are in the results folder.
  To repeat the measurement: quit what holds memory, then
  `LLAMA_SERVER=/Volumes/ARGUS5/AIPROJECTS/llama.cpp-b13132/build/bin/llama-server
  MODEL=<the 00001-of-00002 file> CORPUS=<corpus> scripts/bench/llama_server_direct.py <label> 40960
  500,4000,32000 -- <flags>`; the corpus and flag sets are listed in the SUMMARY.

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
| The released builds (0.2.3 and the Beta 0.3.0-beta.4) contain serde_json 1.0.151, and one of its three advisories is reachable: **RUSTSEC-2026-0650 crashes the gateway.** Checked 2026-12-09 on a build of the v0.2.3 tag with its own lock file: a `POST /v1/chat/completions` with `Content-Type: application/json` whose message `content` is the advisory's nested `$serde_json::private::RawValue` payload (80 layers, 85 KB; 40 layers still parse) overflows a tokio worker stack and aborts the whole process (SIGABRT), which is `llmario serve` or the desktop app, since both run the gateway in-process. Who can send it: any program on the same machine in the default setup (loopback, no API key); with remote access on, only a holder of the API key (without it the guard answers 401 before the body is parsed). A web page cannot: `text/plain` is refused with 400 before parsing, the preflight gets 405 with no CORS header, and a non-loopback `Host` is refused. It is a crash only, not memory corruption (Rust's guard page). The same build with serde_json 1.0.157 (`main`) answers 400 and keeps running. The Beta was not run: it has the same lock entry, the same extractor at `crates/api/src/chat.rs:29` and the same guard, so the same result is expected. Not reachable: -0649 (no `RawValue` in this code) and -0659 (no `bool`-keyed map in this code; dependencies not audited). Not tested: the shipped signed binaries themselves, Windows, whether engine child processes are left behind after the abort, and the other places that parse JSON into `Value` (model-file headers and `config.json` in `crates/model_registry/src/inspect.rs` and `crates/engine/formats/src/safetensors.rs`, model tool-call output in `crates/engine/chat/src/parser/`, search results in `crates/engine/tools/src/search.rs`) | `crates/api/src/chat.rs:29` (`Json<Value>` extractor), `Cargo.lock` at tag v0.2.3 | Medium: local denial of service, no data exposure | owner: ship a 0.2.4 from `main` (the lock file there is fixed), or wait for the next release; and whether to add the crash request as a regression test in `crates/cli/tests/e2e.rs` |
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
7. The engine roadmap ([engine/ROADMAP.md](engine/ROADMAP.md) §3) is proposed, not started: its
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
