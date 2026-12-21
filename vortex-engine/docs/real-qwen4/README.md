# Real Qwen4 inputs and reference outputs

These files let any session repeat the real-model checks and compare against the recorded
results, bit for bit. They were made in stages 6 to 8 and kept only in a session's scratch
folder until 2026-12-15; they are copied here unchanged, except that cargo's build lines were
taken out of the `steps-*.txt` files.

**The model:** Qwen4-35B-A3B, Unsloth UD-Q4_K_XL, a split GGUF of two files (24,719,106,144 and
11,520,258,240 bytes), in `/Volumes/ARGUS5/AIPROJECTS/LLMario-models/qwen4-35b-a3b-gguf-ud-q4_k_xl/`.
Pass the first file. Every run maps 36 GB: it needs the owner's word, Docker stopped first
(`docker desktop stop`, then afterwards `docker desktop start` and
`docker start forma-workflows-n8n-1`), a log line in `docs/OPS_LOG.md`, and `scripts/swap-guard.sh`.

## Inputs (comma-separated token ids, read by `tests/real_logits.rs` as `@<file>`)

| Prompt | Ids | Follow ids | Made by |
|---|---|---|---|
| dense-2000: 2,000 tokens, dense attention | `ids-dense-2000.txt` | `follow-dense-2000.txt` (32) | `scripts/long-prompts-qwen4.py`, `crates/engine-server/tests/real_qwen4.rs`, then `scripts/compare-long-qwen4.py ids` |
| sparse-2100: 2,100 tokens, sparse attention | `ids-sparse-2100.txt` | `follow-sparse-2100.txt` (32) | the same |
| needle-8000: 7,957 tokens, answer "4719" | `ids-needle-8000.txt` | `follow-needle-8000.txt` (38) | the same |
| short: 32 Qwen4 ids, quick checks | `ids-short-32.txt` | — | by hand, stage 8 |
| dense-2000 for Qwen2.5-0.5B | `ids-q25-2000.txt` | `follow-q25.txt` (32) | the dense-2000 text through Qwen2.5's tokenizer, by hand in stage 8; for the small model at `/Volumes/ARGUS5/AIPROJECTS/vortex-models/qwen2.5-0.5b-instruct-q4_k_m.gguf`, which needs no permission |

The Qwen4 follow ids are llama.cpp b13132's own greedy tokens (`compare-long-qwen4.py llama`,
then `ids`), so each step's log-probabilities can be compared with llama.cpp's.
`follow-q25.txt` is not: it is a byte-identical copy of `follow-dense-2000.txt`, reused only to
give the small model 32 steps to follow. `../stage8-host/` holds stage 8's fresh-text inputs (new prose, to
measure cold table rows).

## Reference outputs (`real_logits` stdout: one `{"step": …}` line a step)

| File | Backend | Steps | Recorded |
|---|---|---:|---|
| `steps-dense-2000-metal.txt` | Metal | 33 | stage 7 part E, 2026-12-14. **Every stage 8 change was checked against it: the 33 step lines must be identical** (`diff <(grep '^{"step"' a) <(grep '^{"step"' b)`). |
| `steps-dense-2000.txt` | CPU | 33 | stage 6 part E |
| `steps-sparse-2100.txt` | CPU | 33 | stage 6 part E |
| `steps-needle-8000.txt` | CPU, sparse | 39 | stage 6 part E |
| `steps-needle-8000-dense.txt` | CPU, dense by request (`VORTEX_REAL_DENSE=1`) | 39 | stage 6 part E |

The CPU files were recorded with `VORTEX_REAL_CONTEXT=8192` and prompt chunks of 256 (stage 6
part E). Metal and the CPU do not give the same bits (they sum in different orders): compare a Metal run
with the Metal file. The comparisons against llama.cpp are recorded in
`../MODEL_SUPPORT_PLAN.md` (stage 6 part E, stage 7 part E).

## Running

`run-real.sh` builds `real_logits` for the current tree and runs it on Metal under the swap guard, with a memory sampler beside it. From `vortex-engine/`:

```bash
docs/real-qwen4/run-real.sh <out-dir> <tag> docs/real-qwen4/ids-dense-2000.txt \
    docs/real-qwen4/follow-dense-2000.txt 512 0
diff <(grep '^{"step"' <out-dir>/out-<tag>.txt) <(grep '^{"step"' docs/real-qwen4/steps-dense-2000-metal.txt)
```

**A run passed** when `run-real.sh` prints `rc 0`, `guard-<tag>.log` has no `STOPPED` line,
and the `diff` prints nothing.

**Other inputs:**
- sparse-2100 and needle-8000 do not fit the default context of 2,048 (prompt plus follow ids
  must fit): put `VORTEX_REAL_CONTEXT=8192` before the command.
- To repeat a CPU file:
  `VORTEX_REAL_BACKEND=cpu VORTEX_REAL_CONTEXT=8192 docs/real-qwen4/run-real.sh <out-dir> <tag> <ids> <follow> 256 0`,
  adding `VORTEX_REAL_DENSE=1` for `steps-needle-8000-dense.txt`, then diff against the CPU
  file. A CPU run maps the same 36 GB and takes 7 to 30 minutes of prompt time (424 s for
  dense-2000, 1,754 s for needle-8000); it needs the owner's word and Docker stopped too.
- Qwen2.5-0.5B:
  `VORTEX_QWEN4_MODEL=/Volumes/ARGUS5/AIPROJECTS/vortex-models/qwen2.5-0.5b-instruct-q4_k_m.gguf docs/real-qwen4/run-real.sh <out-dir> <tag> docs/real-qwen4/ids-q25-2000.txt docs/real-qwen4/follow-q25.txt 512 0`.
  There is no recorded reference for it; compare two builds with each other.

The other switches of `tests/real_logits.rs` (its header, and comments in the test body): `VORTEX_REAL_CONTEXT`,
`VORTEX_REAL_DENSE=1` (CPU only), `VORTEX_REAL_PROFILE=1` (per-kernel GPU time; same bits),
`VORTEX_REAL_CONCURRENCY=0` (the MoE overlap off; same bits).
