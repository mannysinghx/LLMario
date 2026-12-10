# Qwen4-35B-A3B on llama.cpp build 13132, direct (2026-12-10)

First load of the model on this Mac, outside LLMario, to learn what it needs before any LLMario change.

- **Machine:** Apple M4 Max, 64 GB (Darwin 27.0.0). Docker Desktop was quit for the runs (05:25–05:40 PST);
  other desktop apps stayed open. About 25 GB was unused at the start, swap held 8.3 GB.
- **Engine:** llama.cpp `1.1.1-dev (build 13132, commit 756aea708)`, built from source, Metal.
- **Model:** `unsloth/Qwen4-35B-A3B-GGUF` revision 3260a77, UD-Q4_K_XL: 24.72 GB weights plus the
  11.52 GB n-gram table (`per_layer_token_embd`) in the second file. Both files on the external drive.
- **Script:** `scripts/bench/llama_server_direct.py <label> 40960 500,4000,32000 -- <flags>`.
  One request per prompt size, 256 tokens generated, temperature 0, thinking off, prompt cache off.
- **Corpus:** `cat docs/engine/ARCHITECTURE.md docs/PHASES_16GB_AND_SPEED.md docs/BENCHMARK_PLAN.md`
  at commit 63f313a (sha256 cbc42532…).
- Raw engine logs and the memory samples are kept outside the repo (they name other programs running on
  the machine). The `.jsonl` files here are the script's output, one per server start.

## Flag sets

| Label | Flags added to the script's defaults |
|---|---|
| a | `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` |
| b | a plus `--spec-type draft-mtp --spec-draft-n-max N` |
| c | LLMario's flags when it splits layers or sets GPU layers itself: `--load-mode none --batch-size 2048 --ubatch-size 512 --flash-attn auto --cache-reuse 256 --cache-ram 1024 --ctx-checkpoints 2 --threads 12` |
| d | a plus c's flags without `--load-mode none` (close to what LLMario really passed for this model, see below) |
| n | `--load-mode none` only |

## Speed

Generation, tokens per second, by prompt size (551 / 3,861 / 31,013 tokens):

| Run (time) | Flags | 551 | 3,861 | 31,013 |
|---|---|---|---|---|
| a (05:26) | a | 73.1 | 72.7 | 66.9 |
| b-n2 (05:28) | b, N=2 | 96.3 | 89.9 | 87.8 |
| b-n1 (05:28) | b, N=1 | 91.8 | 86.4 | 72.9 |
| c (05:30) | c | 42.1 | 64.8 | 27.7 |
| c2 (05:32) | c | 23.9 | 52.8 | 18.7 |
| a2 (05:33) | a | 22.0 | 22.6 | 31.8 |
| d (05:35) | d | 75.0 | 70.5 | 67.5 |
| a3, a4, a5 (05:36–05:37) | a | 73.6, 74.1, 74.5 | 73.9, 73.8, 74.0 | not run |
| c3, c4 (05:36–05:37) | c | 74.9, 73.3 | 72.8, 72.8 | not run |
| d2 (05:37) | d | 74.5 | 73.6 | not run |
| n1 (05:38) | n | 73.5 | 71.9 | not run |
| c5 (05:38) | c | 74.6 | 73.1 | 69.9 |
| a6 (05:39) | a | not run | not run | 36.9 |

- **The flags make no difference to speed.** Both flag sets gave 70–75 tok/s on short prompts and
  67–70 tok/s after a 31,013-token prompt (23 readings), and both also gave slow readings (10 readings,
  19–65 tok/s: all of c, c2, a2 between 05:30 and 05:35, and a6).
- **The cause of the slow readings is not identified.** Swap did not grow in any run. During a6 other
  programs were busy (`duetexpertd` about 90% of a core, Spotlight, `git`); no process samples exist for
  05:30–05:35. Treat 70–75 tok/s as the speed on a quiet machine, not a guarantee.
- **MTP drafting:** N=2 gave 88–96 tok/s (62–69% of drafts accepted), N=1 73–92 tok/s (73–81% accepted).
  One run each, both in the quiet period right after run a; against a's figures that is +24% to +32% for N=2.
- **Prompt reading:** 910–1,160 tok/s on prompts of 3,861 tokens and more in the quiet runs
  (a 31,013-token prompt takes 29–34 s); 450–990 tok/s on the 551-token prompt.
- **Load time:** 6–10 s with the files not in the file cache, 1.5–2 s when they were (mmap only).

## Memory

| | `--load-mode none` | `--load-mode mmap` |
|---|---|---|
| `/usr/bin/footprint` after load | about 24 GiB | 1.35 GiB (1.46 with MTP) |
| footprint after the 31,013-token prompt | about 24 GiB | 1.6–2.5 GiB |
| RSS after load | 23.4–23.6 GiB | 23.9–24.4 GiB |
| RSS after the 31,013-token prompt | 27.6–27.8 GiB | 28.2–29.6 GiB |

- `footprint` prints whole gigabytes at this size, so "about 24 GiB" is 24 ± 0.5. With mmap the weights
  are mapped file pages, which `footprint` does not count; RSS shows they are resident all the same.
- **The n-gram table is not loaded into memory in either mode,** with or without `--lazy-mode on` and
  `-ot per_layer_token_embd=CPU` (run n1 passed neither). RSS grows 3–4 GiB beyond the footprint over a
  31,013-token prompt; that growth is taken to be table rows read from disk (not checked page by page).
- Swap in use did not grow in any run (8.3 GB before, 8.2 GB after).
- Engine log, c runs: `cache_reuse is not supported by this context, it will be disabled`, and one
  context checkpoint is 63.1 MiB (LLMario read 62.8 MiB from the header).
- Without MTP flags the 30 tensors of block 40 (the MTP head) are reported unused and ignored.

## Against LLMario's planner (`llmario model fit`, read from the header, no load)

| | Planner | Measured |
|---|---|---|
| Weights in memory | 33.75 GiB | about 23–24 GiB (the table stays on disk) |
| Total at 8,192 context | 38.72 GiB | about 24 GiB footprint at 40,960 context, 31,013 tokens used |
| Generation speed | about 13 tok/s | 70–75 tok/s, 88–96 with MTP N=2 |

## Not measured

Context above 131,072; thinking effort levels (LLMario cannot set them, see below); images
(`mmproj`); other quantizations; repeat runs of MTP; the model's answers for correctness.

## Through LLMario itself (06:08–06:17 PST, same day)

CLI built from branch `release-0.2.4` at 837fab4 (`llmario 0.2.4`), a temporary `LLMARIO_HOME` on the
external drive holding only `[backends.llamacpp] server_path` for build 13132, the model registered with
`llmario model add`, then `llmario serve` on a spare loopback port and `llmario run`. Docker Desktop was
running again. Output: the `llmario-*.jsonl` files here, made by `gateway_tests.py` and
`gateway_prompts.py` (also here).

**It works as LLMario is today.** `model add`, `doctor`, `model fit`, `serve`, `run`, streaming, a second
turn (prompt cache used), sampling settings, and a clean stop of the engine all behaved.

LLMario launched the engine with: `--ctx-size 8192 --parallel 1 --batch-size 2048 --ubatch-size 512
--n-gpu-layers 999 --flash-attn auto --jinja --cache-reuse 256 --cache-ram 1024 --ctx-checkpoints 2
--threads 12 --no-webui --spec-type draft-mtp --spec-draft-n-max 1`. No `--load-mode`: the adapter adds
`--load-mode none` only for split or explicitly set GPU layers (`crates/adapter_llamacpp/src/lib.rs:270`),
so flag set c above was not what LLMario uses for this model. MTP drafting came on by itself.

| Through the gateway | Context 8,192 (default) | Context 131,072 |
|---|---|---|
| Generation, prompt 543 / 3,853 tokens | 91.1 / 90.3 tok/s | 92.5 / 90.3 tok/s |
| Generation, prompt 6,640 tokens | 90.0 tok/s | not run |
| Generation, prompt 31,005 tokens | not run (a prompt of about 11,000 tokens was refused) | 78.3 tok/s |
| Generation, prompt 103,217 tokens | not run | 62.0 tok/s |
| Prompt reading | 860–1,010 tok/s | 1,030–1,060; 891 at 31,005; 563 at 103,217 (183 s) |
| Engine `footprint` | 0.67 GiB after load, 1.57 GiB after the prompts | 4.9 GiB at 103,473 tokens (peak 5.1) |
| Engine RSS | 18.6–20.8 GiB | 29.3 GiB at 103,473 tokens (highest sample 31.2) |
| LLMario's estimate | 38.72 GiB | 41.30 GiB |
| Load | 15.3 s first time | 2.9 s (files in the file cache) |

- Short questions ran at 81–102 tok/s; one reading (second turn of a two-turn chat) was 47.7 tok/s.
- Swap in use grew from 8.2 to 10.3 GB during the 131,072-context run and the internal disk went from
  26 to 24 GB free. Docker's VM and other apps were running; the engine itself held about 31 GiB.
- A prompt over the context is refused at once with a clear message (`context_length_exceeded`, "restart
  with a larger --context").

### Gaps found

| Gap | Evidence |
|---|---|
| Thinking cannot be switched off or tuned | `chat_template_kwargs` and `reasoning_effort` are dropped without a word (`crates/api/src/validate.rs:278`); with seed 1 and temperature 0 the reply was identical with and without them. Thinking is always on: in the long-prompt tests all 256 tokens went to reasoning and the answer was empty. |
| No tool calling, no JSON mode | HTTP 400 `unsupported_feature`: both exist only in LLMario's own engine, which has no Qwen4 support. |
| Planned memory too high | 38.72 and 41.30 GiB planned against about 21 and 31 GiB resident. `model fit` says 482,304 tokens is the largest context that fits and refuses 1,048,576 (60.55 GiB). |
| Predicted speed wrong | "~13 tok/s" against 62–100 measured. |
| False warning | "only 16.81 GiB is available right now … the model would be read from storage again for every token and replies would be very slow": replies came at 87 tok/s in that same run. |
| `--cache-reuse 256` has no effect | llama.cpp: "cache_reuse is not supported by this context, it will be disabled". |
| MTP drafts one token | Default `--spec-draft-n-max 1`; two tokens measured faster in the direct runs above (one run). |
| Wrong label | The file is UD-Q4_K_XL; LLMario shows `Q4_K_M`. Family is empty (no catalog entry). |
| No images | LLMario passes no `--mmproj`; not tried. |

### After the fixes on branch `qwen4-thinking-planner` (06:36–06:42 PST)

CLI 0.2.3 built from that branch (working tree, before the commit), the same temporary home,
llama.cpp build 13132, default context 8,192, MTP drafting at 1 token. The machine was not quiet:
Docker's VM was running, swap stood at 8.8 GB of 10 GB before the load, and another container was
started by something else during the runs. One run of each; raw rows in
`llmario-thinking-control.jsonl`, written by `thinking_control.py <base url> <model id>`.

Thinking control, one fixed question, seed 1, temperature 0 (through `llmario serve`):

| Sent | Result |
|---|---|
| nothing | 110 tokens, 161 characters of reasoning, 95 tok/s |
| `chat_template_kwargs: {"enable_thinking": false}` | 13 tokens, no reasoning, 100 tok/s |
| `enable_thinking: false` | 13 tokens, no reasoning, 101 tok/s |
| `reasoning_effort: "none"` or `"off"` | 13 tokens, no reasoning, 100 and 101 tok/s |
| `reasoning_effort: "low"` | 89 tokens, 102 characters of reasoning, 97 tok/s |
| `reasoning_effort: "high"` | 110 tokens, the same reply as with nothing sent, 99 tok/s |
| `reasoning_effort: "medium"` | HTTP 400 `invalid_request`: llama.cpp says the template supports low, high, xhigh |
| `reasoning_effort: "none"` with `chat_template_kwargs: {"enable_thinking": true}` | 110 tokens with reasoning (the template variable wins) |
| `enable_thinking: "no"`; `chat_template_kwargs: {"messages": …}` | HTTP 400 `invalid_request` from the gateway, engine not called |

`llmario run --reasoning-effort none`: 13 tokens, 95.9 tok/s. Without the option: 110 tokens,
53.4 tok/s (started seconds after the previous engine exited). `--reasoning-effort medium`: the
engine's refusal above is shown.

Planner, `llmario model fit` after `llmario model refresh` (which now reads both shards' headers
and recorded 3.16 GB read per token, 21.94 GB of expert weights of which 0.69 GB per token, and
11.52 GB read on demand):

| | Before | After | Measured |
|---|---|---|---|
| Weights | 33.75 GiB | 23.02 GiB | 23.01 GiB of tensors in shard 1 |
| Total at 8,192 tokens | 38.72 GiB | 27.10 GiB | `llmario run` reports 23.72 GiB for the engine after load |
| Total at 131,072 tokens | 41.30 GiB | 29.68 GiB | about 31 GiB resident at 103,473 tokens (06:07 run) |
| 1,048,576 tokens | refused (60.55 GiB) | refused (48.93 GiB of 48.00) | not run |
| Speed | ~13 tok/s | ~89 tok/s | 70–75 without drafting (direct runs); 81–102 with MTP through LLMario |
| Warning with 12 GiB "available" | "would be read from storage again for every token" | "the OS may compress or swap other apps while loading" | replies at 95–101 tok/s; swap grew 8.8 → 10.2 GB |

Still open after the fixes:

- The speed formula does not know about MTP drafting. Its ~89 tok/s is 19–27% above the plain
  70–75 tok/s and inside the range measured with drafting; that it matches the drafting runs is not
  a result of modelling them.
- `model fit` at 131,072 tokens says the largest context that fits is 1,091,584 tokens, and then
  refuses 1,048,576 by 0.93 GiB. The planned overhead grows with the context (4.09 → 5.84 GiB) and
  the "largest context" figure does not seem to count that; cause not confirmed in the code.
- The "available" figure on macOS is pessimistic (free + inactive + purgeable − compressor pages,
  from the `sysinfo` library): it read 0 MiB seconds after an engine exited, while the kernel's own
  free level was about 62% minutes later. In that state, with the system's pressure level not
  "normal", the strong warning was given and the reply came at 53 tok/s: slower, not the collapse
  the old wording promised. The warning now states a risk and names the pressure level.
- After the model loaded, the system's pressure level went from "normal" to "warning" and back
  between runs. A 64 GB Mac with Docker's VM running is short of memory for this model, although
  replies stayed fast.
- A client that sends `reasoning_effort: "medium"` (the OpenAI default level) gets HTTP 400 with
  this model, where the field used to be dropped. Whether to pass that through as an error or map
  it to a level the model has is the owner's decision.

Not checked through LLMario: the desktop app, `llmario bench`, several requests at once, the
`balanced`/`throughput` profiles, long idle then reuse, answer quality.
