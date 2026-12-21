# Stage 8B.5 and 8B.6 on Apple M4 Max

With the new Metal tiles, Vortex processed the 2,000-token prompt in **2.495 s**
at the median. That saved **0.403 s** against 8B.4, a 13.9% time reduction and
a 16.1% throughput gain. llama.cpp finished 0.707 s sooner than 8B.6.

| Configuration | Median wall time | Tokens/s at median time | Median GPU time |
|---|---:|---:|---:|
| Vortex through 8B.4 | 2.898 s | 690.17 | 2.638 s |
| Vortex through 8B.6 | 2.495 s | 801.60 | 2.237 s |
| llama.cpp b13132 | 1.788 s | 1,118.63 | — |

## Repeatability

Two series on the same Mac, three timed rounds per series. Times below are
wall seconds for prefill only. In each series, the three engines first had
one warmup each. The six measured rounds all count, including the slower
first round. Throughput is 2,000 divided by the median of the six durations.
Background workloads varied. Use the paired results here to estimate the
effect of the changes instead of comparing with [earlier runs](SIMD.md).

| Series | Round | 8B.4 | 8B.6 | llama.cpp |
|---|---:|---:|---:|---:|
| A | 1 | 6.810731 | 4.072614 | 2.556459 |
| A | 2 | 3.246241 | 2.699475 | 1.834428 |
| A | 3 | 3.018778 | 2.497070 | 1.835051 |
| B | 1 | 2.776864 | 2.396169 | 1.704742 |
| B | 2 | 2.573575 | 2.492941 | 1.714912 |
| B | 3 | 2.683316 | 2.383265 | 1.741379 |

8B.6 was faster in all six pairs. The throughput gain from each series'
median was 20.3% in A and 12.0% in B. Single-switch timings in the
[raw data](tile-runs.json) are exploratory. They cannot establish the
separate contributions of 8B.5 and 8B.6.

- Apple M4 Max, 64 GB. Same local Unsloth Qwen4-35B-A3B UD-Q4_K_XL GGUF
  pair for both Vortex configurations and llama.cpp b13132 (756aea708),
  with all 42 layers offloaded in llama.cpp. Docker stayed running.
  Each model process used the swap guard. No rental or external upload.
- Same [2,000 input IDs](../real-qwen4/ids-dense-2000.txt), context 2,048,
  FP16 KV and chunks 512, 512, 512 and 464. Each chunk submits its body
  and last token separately with synchronization. Timings exclude loading
  and the [32 forced follow-up IDs](../real-qwen4/follow-dense-2000.txt).
  Each process starts fresh. Measured order rotates through 8B.6/8B.4/llama,
  8B.4/llama/8B.6, then llama/8B.6/8B.4.
- For every round both Vortex configurations gave the same top token and
  recorded top log probability at all 33 positions. Both differed from
  llama.cpp at positions 4 and 30 (zero-based). This checks one forced
  continuation and does not establish full-logit or free-generation parity.

## Implementation

Stage 8B.5 uses a 64-feature × 64-token Q8_0 tile with 256 threads for
eligible batches of 64 or more. Signed bytes are scaled in FP32. The kernel
fetches activations before the barrier and stores complete, unbiased tiles
directly. Bias and boundary tiles use checked output stores. Smaller batches
retain the existing paths. The initial 128-thread wide design was slower
and was discarded.

Stage 8B.6 builds one index shared by gate, up and down. Each expert's
assignments are divided into groups of at most 32. Each group computes
8, 16, 24 or 32 rows according to the actual number of assignments.
Inactive SIMD groups still reach each barrier. This applies to the grouped
Q4_K, Q5_K and Q6_K path. Both optimizations retain FP32 accumulation.

The two additional Metal launch switches are `VORTEX_WIDE_Q8=1` and
`VORTEX_ADAPTIVE_MOE=1`. Enable them with the existing `VORTEX_GROUPED_MOE=1`,
`VORTEX_SIMD_DELTA=1` and `VORTEX_SIMD_Q8=1` for the tested configuration.
Defaults are unchanged.

## Reproduce

Run from the Vortex workspace with a local static build of llama.cpp b13132
and the first model shard specified. Use fresh result directories.

```sh
export L=/path/to/llama.cpp-b13132
export VORTEX_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
export VORTEX_BENCH_TILES=1
scripts/bench-grouped.sh target/tiles-a
scripts/bench-grouped.sh target/tiles-b
python3 -I scripts/summarize-grouped.py target/tiles-a target/tiles-b
```

In the logs and JSON, base means 8B.4, group means 8B.6, and llama means
llama.cpp. Index 0 marks warmups.
