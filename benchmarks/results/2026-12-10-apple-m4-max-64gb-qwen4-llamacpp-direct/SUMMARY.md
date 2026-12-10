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
| c | LLMario's flags today: `--load-mode none --batch-size 2048 --ubatch-size 512 --flash-attn auto --cache-reuse 256 --cache-ram 1024 --ctx-checkpoints 2 --threads 12` |
| d | a plus c's flags without `--load-mode none` |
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

| | `--load-mode none` (LLMario today) | `--load-mode mmap` |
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

Through LLMario itself (gateway, supervisor, registry); context above 40,960; thinking on; images
(`mmproj`); other quantizations; repeat runs of MTP; the model's answers for correctness.
