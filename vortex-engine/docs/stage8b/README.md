# Stage 8B.1 and 8B.2 on Apple M4 Max

The new Metal path processed the 2,000-token prompt in **5.279 seconds** at the median,
saving 3.714 seconds compared with the original Vortex path. llama.cpp completed it
in 1.731 seconds. Both Vortex paths used the same release binary.

| Engine | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median tokens/s | Median GPU time (s) |
|---|---:|---:|---:|---:|---:|
| Vortex reference | 8.993352 | 9.793250 | 8.898307 | 222.39 | 8.506 |
| Vortex grouped | 5.471141 | 5.278874 | 5.028067 | 378.87 | 4.587 |
| llama.cpp b13132 | 1.731103 | 1.973382 | 1.719828 | 1155.33 | — |

The 1.704× throughput gain is for both changes together. The benchmark does not
isolate grouping from matrix instructions. Even the fastest grouped run took
longer than all three llama.cpp runs. Reprofile the new path before estimating
what improving the recurrent and dense kernels could save.

## Conditions and correctness

- M4 Max, 64 GB. Baseline code from df19495. llama.cpp b13132 (756aea708),
  42/42 layers offloaded. Same Unsloth Qwen4-35B-A3B UD-Q4_K_XL pair of
  24,719,106,144 and 11,520,258,240 bytes. Both use Metal, FP16 KV, 2,048 context.
- Both harnesses consumed [the same IDs](../real-qwen4/ids-dense-2000.txt).
  Each 512, 512, 512, 464 chunk submitted its body then the final token
  separately, with synchronization and logits on the final token. Time excludes
  model load and the [32 forced continuation tokens](../real-qwen4/follow-dense-2000.txt).
  No prompt cache reuse. A fresh process ran each trial. Run zero warmed file
  caches for each path and is excluded. Measured order was grouped/reference/llama,
  reference/llama/grouped, llama/grouped/reference.
- Docker remained running. Each process was guarded against >2 GiB sampled swap
  growth. None was stopped. System swap increased from 29,420 to 33,337 MiB over
  the full series. File residency and background load were uncontrolled.
- In every measured round grouped and reference Vortex agreed on all 33 top
  tokens. Maximum absolute change in their top log probability was 0.030178.
  Both Vortex paths differed from llama.cpp at zero-based positions 4 and 30.
  These are forced-prefix comparisons on one prompt, not free-running equivalence.
  [Per-run predictions, timings and guard logs](runs.json) include warmups.

## Use and reproduce

Set `VORTEX_GROUPED_MOE=1` when launching Vortex on Metal. The default preserves
the original arithmetic. The grouped path needs at least 32 tokens, at most
256 experts, compatible GPU threadgroups and Q4_K, Q5_K or Q6_K on all three
routed projections. Other calls use the original kernels.

The GPU builds one assignment map per MoE layer and reuses it for gate, up
and down. A 128-thread group computes 64 features for up to 16 assignments
with float SIMD-group matrices. Results scatter back to original choice slots
before weighted combination. SIMD reduction order may affect rounding.

From the Vortex workspace with a static build of llama.cpp b13132 and the model
files available, run the following under the same workload conditions.

```sh
L=/path/to/llama.cpp-b13132 \
VORTEX_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
scripts/bench-grouped.sh target/bench8b-repeat
```

The script enables the fast path via `VORTEX_REAL_GROUPED=1` in the direct
backend test. The scheduler launch switch is separate. Full logs go in the
specified directory. Use a fresh output directory for each series.

[Stage 8B.3–4 results and profiles](SIMD.md) compare this grouped path with the new SIMD kernels and llama.cpp.

[Stages 8B.5 and 8B.6](TILES.md) compare tuned tiles with 8B.4 and llama.cpp across six paired rounds.

[Stage 8B.7](FUSION.md) compares fused expert projections and SwiGLU with 8B.6 and llama.cpp.

[Stage 8B.8](ATTENTION.md) profiles matrix multiplication and attention and compares paged attention scheduling across six rounds.

[Stage 8B.9](NARROW.md) compares isolated Q8 and expert projections, then tests narrow Q8 tiles on nine matched prefill rounds.

[Stage 8B.10](GATES.md) compares paired Q4_K and Q5_K decoding in fused expert projections and nine matched prefill rounds.

[Stage 8B.11](LARGE.md) compares large Q8 QKV and output projections and nine matched prefill rounds.

[Stage 8B.12](RESIDENCY.md) profiles Metal dispatch and synchronization, then compares early weight residency across nine matched prefill rounds.

[Stage 8B.13](WARM.md) compares repeated prompts on loaded models and measures a four-row DeltaNet kernel.

[Stage 8B.14](SPLIT-Q8.md) tests direct Q8 writes to QKV and gate buffers with repeated prompts and a same-process crossover.
